use std::cell::Cell;

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(true) };
}

pub fn is_grad_enabled() -> bool {
    ENABLED.get()
}

/// Runs a closure with reverse-mode recording disabled on the current thread.
pub fn no_grad<T>(run: impl FnOnce() -> T) -> T {
    with_grad_enabled(false, run)
}

/// Runs a closure with reverse-mode recording enabled on the current thread.
pub fn enable_grad<T>(run: impl FnOnce() -> T) -> T {
    with_grad_enabled(true, run)
}

fn with_grad_enabled<T>(enabled: bool, run: impl FnOnce() -> T) -> T {
    struct Restore(bool);

    impl Drop for Restore {
        fn drop(&mut self) {
            ENABLED.set(self.0);
        }
    }

    let _restore = Restore(ENABLED.replace(enabled));
    run()
}
