use super::{base, call, global, place, read, title};
use crate::patching::replace::ReplaceError;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

const PREPARE: usize = 0x509_b9b0;
const VIEWS: usize = 0x98f_6a00;
const COLORS: usize = 0x49_4c90;
const PORTALS: usize = 0x1_5960;
const SHORT: [usize; 7] = [
    0xbd_a5b0, 0x22a_1b70, 0x392_ee80, 0x3d8_2be0, 0x3d8_2cb0, 0x3d8_3340, 0x3e5_ee60,
];

const COUNT: usize = 0x3c;
const TASKS: usize = 0x40;
const RUN: usize = 0x50;
const LANE: usize = 0x73;
const NEXT: usize = 0x90;
const NEXT_COUNT: usize = 0x98;
const NEXT_WEAK: usize = 0xc0;
const BEFORE: usize = 0xc9;
const LEFT: usize = 0xcb;
const STRONG_LEFT: usize = 0xcc;
const MOST: u16 = 191;

type Prepare = unsafe extern "win64" fn(usize);
type Allocate = unsafe extern "win64" fn(usize, usize) -> usize;

#[derive(Clone, Copy)]
struct Task {
    slot: usize,
    at: usize,
    run: usize,
}

impl Task {
    unsafe fn holds(&self, tasks: usize) -> bool {
        unsafe {
            read::<usize>(tasks + self.slot * 8) == self.at
                && read::<usize>(self.at + RUN) == base() + self.run
        }
    }
}

struct Order {
    first: Task,
    then: Task,
    next: [usize; 2],
    weak: [usize; 2],
    count: u16,
    on: bool,
}

struct Graph {
    at: usize,
    tasks: usize,
    count: u32,
    short: Vec<Task>,
    order: Option<Order>,
}

static GRAPHS: Mutex<Vec<Graph>> = Mutex::new(Vec::new());

const WAYS: usize = 4;
const SETS: usize = 32;

struct Way {
    graph: AtomicUsize,
    tasks: AtomicUsize,
}

#[repr(align(64))]
struct Set([Way; WAYS]);

static ARRANGED: [Set; SETS] = [const {
    Set([const {
        Way {
            graph: AtomicUsize::new(0),
            tasks: AtomicUsize::new(0),
        }
    }; WAYS])
}; SETS];

fn arranged(graph: usize) -> &'static Set {
    &ARRANGED[(graph >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 59]
}

impl Set {
    fn holds(&self, graph: usize, tasks: usize) -> bool {
        self.0.iter().any(|way| {
            way.graph.load(Ordering::Acquire) == graph && way.tasks.load(Ordering::Relaxed) == tasks
        })
    }

    fn keep(&self, graph: usize, tasks: usize) {
        let own = |way: &&Way| way.graph.load(Ordering::Relaxed) == graph;
        let free = |way: &&Way| way.graph.load(Ordering::Relaxed) == 0;
        let way = self.0.iter().find(own).or_else(|| self.0.iter().find(free));
        let way = way.unwrap_or(&self.0[0]);
        way.graph.store(0, Ordering::Release);
        way.tasks.store(tasks, Ordering::Release);
        way.graph.store(graph, Ordering::Release);
    }
}

unsafe fn put<T>(at: usize, value: T) {
    unsafe { (at as *mut T).write_unaligned(value) }
}

impl Order {
    unsafe fn between(first: Task, then: Task) -> Option<Self> {
        unsafe {
            let count = read::<u16>(first.at + NEXT_COUNT);
            let next = read::<usize>(first.at + NEXT);
            let weak = read::<usize>(first.at + NEXT_WEAK);
            let old = usize::from(count);
            if count == 0
                || count >= MOST
                || (0..old).any(|i| read::<usize>(next + i * 8) == then.at)
            {
                return None;
            }
            let allocate = title::<Allocate>(0x4d9_c140);
            let longer = (allocate(8, (old + 1) * 8), allocate(8, old + 1));
            if longer.0 == 0 || longer.1 == 0 {
                return None;
            }
            for i in 0..old {
                put(longer.0 + i * 8, read::<usize>(next + i * 8));
                put(longer.1 + i, read::<u8>(weak + i));
            }
            put(longer.0 + old * 8, then.at);
            put(longer.1 + old, 1u8);
            Some(Self {
                first,
                then,
                next: [next, longer.0],
                weak: [weak, longer.1],
                count,
                on: false,
            })
        }
    }

    unsafe fn apply(&mut self, tasks: usize) -> bool {
        unsafe {
            let now = usize::from(self.on);
            let same = self.first.holds(tasks)
                && self.then.holds(tasks)
                && read::<usize>(self.first.at + NEXT) == self.next[now]
                && read::<usize>(self.first.at + NEXT_WEAK) == self.weak[now]
                && read::<u16>(self.first.at + NEXT_COUNT) == self.count + now as u16;
            if !same || self.on {
                return same;
            }
            put(self.first.at + NEXT, self.next[1]);
            put(self.first.at + NEXT_WEAK, self.weak[1]);
            put(self.first.at + NEXT_COUNT, self.count + 1);
            for at in [BEFORE, LEFT, STRONG_LEFT] {
                put(
                    self.then.at + at,
                    read::<u8>(self.then.at + at).wrapping_add(1),
                );
            }
            self.on = true;
            true
        }
    }
}

impl Graph {
    unsafe fn read(at: usize, tasks: usize, count: u32) -> Self {
        unsafe {
            let all = |wanted: &[usize]| -> Vec<Task> {
                (0..count as usize)
                    .filter_map(|slot| {
                        let at = read::<usize>(tasks + slot * 8);
                        let run = read::<usize>(at + RUN).wrapping_sub(base());
                        wanted.contains(&run).then_some(Task { slot, at, run })
                    })
                    .collect()
            };
            let mut short = all(&SHORT);
            short.retain(|task| read::<u8>(task.at + LANE) == 1);
            let order = if at == global::<usize>(VIEWS) {
                match (all(&[COLORS]).as_slice(), all(&[PORTALS]).as_slice()) {
                    (&[first], &[then]) => Order::between(first, then),
                    _ => None,
                }
            } else {
                None
            };
            Self {
                at,
                tasks,
                count,
                short,
                order,
            }
        }
    }

    unsafe fn arrange(&mut self) {
        unsafe {
            for task in &self.short {
                if task.holds(self.tasks) && read::<u8>(task.at + LANE) != 0 {
                    put(task.at + LANE, 0u8);
                }
            }
            if let Some(order) = &mut self.order
                && !order.apply(self.tasks)
            {
                self.order = None;
            }
        }
    }
}

unsafe fn arrange(graph: usize, tasks: usize) {
    unsafe {
        let count = read::<u32>(graph + COUNT);
        let Ok(mut graphs) = GRAPHS.lock() else {
            return;
        };
        let place = graphs.binary_search_by_key(&graph, |known| known.at);
        let slot = match place {
            Ok(slot) => {
                if (graphs[slot].tasks, graphs[slot].count) != (tasks, count) {
                    graphs[slot] = Graph::read(graph, tasks, count);
                }
                slot
            }
            Err(slot) => {
                graphs.insert(slot, Graph::read(graph, tasks, count));
                slot
            }
        };
        graphs[slot].arrange();
    }
}

unsafe extern "win64" fn prepare(graph: usize) {
    unsafe {
        let tasks = read::<usize>(graph + TASKS);
        let set = arranged(graph);
        if !set.holds(graph, tasks) {
            arrange(graph, tasks);
            set.keep(graph, tasks);
        }
        title::<Prepare>(PREPARE)(graph);
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let calls = [call(
        "graph_prepare",
        0x509_b445,
        PREPARE,
        prepare as *const () as usize,
    )];
    place("lanes", &[], &calls)?;
    Ok(())
}
