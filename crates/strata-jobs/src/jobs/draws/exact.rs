const SMALL: usize = 32;
const FEW: usize = 40;

pub(super) fn partition<T: Copy>(items: &mut [T], keep: impl Fn(&T) -> bool) -> usize {
    let (mut first, mut last) = (0, items.len());
    loop {
        while first < last && keep(&items[first]) {
            first += 1;
        }
        if first == last {
            return first;
        }
        loop {
            last -= 1;
            if first == last {
                return first;
            }
            if keep(&items[last]) {
                break;
            }
        }
        items.swap(first, last);
        first += 1;
    }
}

pub(super) fn sort<T: Copy>(items: &mut [T], less: &impl Fn(&T, &T) -> bool) {
    divide(items, items.len(), less);
}

pub(super) fn divide<T: Copy>(
    mut items: &mut [T],
    mut ideal: usize,
    less: &impl Fn(&T, &T) -> bool,
) {
    loop {
        if items.len() <= SMALL {
            return insert(items, less);
        }
        if ideal == 0 {
            return heap(items, less);
        }
        let (low, high) = split(items, less);
        ideal = (ideal >> 1) + (ideal >> 2);
        let (left, rest) = std::mem::take(&mut items).split_at_mut(low);
        let right = &mut rest[high - low..];
        if left.len() < right.len() {
            divide(left, ideal, less);
            items = right;
        } else {
            divide(right, ideal, less);
            items = left;
        }
    }
}

fn insert<T: Copy>(items: &mut [T], less: &impl Fn(&T, &T) -> bool) {
    for at in 1..items.len() {
        let item = items[at];
        let mut hole = at;
        if less(&item, &items[0]) {
            items.copy_within(0..at, 1);
            hole = 0;
        } else {
            while less(&item, &items[hole - 1]) {
                items[hole] = items[hole - 1];
                hole -= 1;
            }
        }
        items[hole] = item;
    }
}

fn median<T: Copy>(
    items: &mut [T],
    first: usize,
    middle: usize,
    last: usize,
    less: &impl Fn(&T, &T) -> bool,
) {
    if less(&items[middle], &items[first]) {
        items.swap(middle, first);
    }
    if less(&items[last], &items[middle]) {
        items.swap(last, middle);
        if less(&items[middle], &items[first]) {
            items.swap(middle, first);
        }
    }
}

fn split<T: Copy>(items: &mut [T], less: &impl Fn(&T, &T) -> bool) -> (usize, usize) {
    let count = items.len();
    let (middle, end) = (count / 2, count - 1);
    if end > FEW {
        let step = count >> 3;
        median(items, 0, step, 2 * step, less);
        median(items, middle - step, middle, middle + step, less);
        median(items, end - 2 * step, end - step, end, less);
        median(items, step, middle, end - step, less);
    } else {
        median(items, 0, middle, end, less);
    }
    let (mut low, mut high) = (middle, middle + 1);
    while 0 < low && !less(&items[low - 1], &items[low]) && !less(&items[low], &items[low - 1]) {
        low -= 1;
    }
    while high < count && !less(&items[high], &items[low]) && !less(&items[low], &items[high]) {
        high += 1;
    }
    let (mut above, mut below) = (high, low);
    loop {
        while above < count {
            if !less(&items[low], &items[above]) {
                if less(&items[above], &items[low]) {
                    break;
                }
                if high != above {
                    items.swap(high, above);
                }
                high += 1;
            }
            above += 1;
        }
        while 0 < below {
            if !less(&items[below - 1], &items[low]) {
                if less(&items[low], &items[below - 1]) {
                    break;
                }
                low -= 1;
                if low != below - 1 {
                    items.swap(low, below - 1);
                }
            }
            below -= 1;
        }
        match (below == 0, above == count) {
            (true, true) => return (low, high),
            (true, false) => {
                if high != above {
                    items.swap(low, high);
                }
                high += 1;
                items.swap(low, above);
                low += 1;
                above += 1;
            }
            (false, true) => {
                below -= 1;
                low -= 1;
                if below != low {
                    items.swap(below, low);
                }
                high -= 1;
                items.swap(low, high);
            }
            (false, false) => {
                below -= 1;
                items.swap(above, below);
                above += 1;
            }
        }
    }
}

fn sift<T: Copy>(items: &mut [T], top: usize, item: T, less: &impl Fn(&T, &T) -> bool) {
    let count = items.len();
    let (mut hole, mut at) = (top, top);
    let inner = (count - 1) >> 1;
    while at < inner {
        at = 2 * at + 2;
        if less(&items[at], &items[at - 1]) {
            at -= 1;
        }
        items[hole] = items[at];
        hole = at;
    }
    if at == inner && count.is_multiple_of(2) {
        items[hole] = items[count - 1];
        hole = count - 1;
    }
    while top < hole {
        let parent = (hole - 1) >> 1;
        if !less(&items[parent], &item) {
            break;
        }
        items[hole] = items[parent];
        hole = parent;
    }
    items[hole] = item;
}

fn heap<T: Copy>(items: &mut [T], less: &impl Fn(&T, &T) -> bool) {
    for top in (0..items.len() / 2).rev() {
        sift(items, top, items[top], less);
    }
    for last in (1..items.len()).rev() {
        let item = items[last];
        items[last] = items[0];
        sift(&mut items[..last], 0, item, less);
    }
}
