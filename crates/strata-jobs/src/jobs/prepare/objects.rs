use super::lights;
use crate::jobs::image::{Code, call, place, read, same, title};
use crate::patching::replace::ReplaceError;

const BARE: u32 = 0x80_0003;
const LIGHT: usize = 0x4e3_eff0;

type Light = unsafe extern "win64" fn(usize, *mut u8) -> usize;

unsafe extern "win64" fn light(object: usize, loaded: *mut u8) -> usize {
    unsafe {
        let title = title::<Light>(LIGHT);
        let actor = read::<usize>(object + 0x28);
        if actor == 0 {
            return 0;
        }
        let kind = u32::from(read::<u8>(actor + 0x138));
        if kind <= 0x17 && BARE >> kind & 1 != 0 {
            return 0;
        }
        let ask = || (title(object, loaded), loaded.read() != 0);
        match lights::light(read(object + 0x20), ask) {
            Some((light, asked)) => {
                loaded.write(u8::from(asked));
                light
            }
            None => title(object, loaded),
        }
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let code = [
        Code(
            0x3_7b90,
            0x3_7dd6,
            "abb348f510f5c98e5733010d3549dfcab6e5c298a96bfeada7896dd9f1c952ad",
        ),
        Code(
            0x4e3_eff0,
            0x4e3_f01d,
            "6cd45d6e471530cefe9fc3a93c1adfb962409173bc40a06efd1574651700cc2e",
        ),
        Code(
            0x8_fbec,
            0x8_fc14,
            "f422e6731afdf5326259f17165b54883ca717e2497331187e3771ac5bac013eb",
        ),
    ];
    if same("object light", &code) {
        let light = light as *const () as usize;
        place(
            "object light",
            &[],
            &[call("object_light", 0x8_fbf3, LIGHT, light)],
        )?;
    }
    Ok(())
}
