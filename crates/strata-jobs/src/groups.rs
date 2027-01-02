//! Which jobs are placed: `STRATA_JOBS=0` leaves all of them to the title, and
//! `STRATA_JOBS_OFF=body,scene` the groups it names.

pub struct Groups(Vec<String>);

impl Groups {
    pub fn without(names: &str) -> Self {
        Self(
            names
                .split(',')
                .map(|name| name.trim().to_ascii_lowercase())
                .filter(|name| !name.is_empty())
                .collect(),
        )
    }

    pub fn has(&self, name: &str) -> bool {
        !self.0.iter().any(|off| off == name)
    }
}

macro_rules! group {
    ($on:expr, $name:literal => $job:expr) => {
        if $on.has($name) {
            $job?;
        }
    };
}
pub(crate) use group;
