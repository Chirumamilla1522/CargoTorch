use std::any::Any;
use std::cell::{Cell, RefCell};
use std::fmt;
use std::ops::{Deref, Range};
use std::rc::Rc;

use crate::{Error, Result};

/// A stable snapshot of a tensor's values in logical row-major order.
/// It dereferences to a slice and remains valid after subsequent tensor writes.
#[derive(Clone)]
pub struct TensorData<T = f32> {
    values: Rc<[T]>,
    range: Range<usize>,
}

impl<T> TensorData<T> {
    pub(super) fn new(values: Rc<[T]>, range: Range<usize>) -> Self {
        Self { values, range }
    }
}

impl<T> Deref for TensorData<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        &self.values[self.range.clone()]
    }
}

impl<T> AsRef<[T]> for TensorData<T> {
    fn as_ref(&self) -> &[T] {
        self
    }
}

impl<T: PartialEq, U: AsRef<[T]>> PartialEq<U> for TensorData<T> {
    fn eq(&self, other: &U) -> bool {
        self.as_ref() == other.as_ref()
    }
}

impl<T: fmt::Debug> fmt::Debug for TensorData<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_ref().fmt(formatter)
    }
}

pub(super) struct Storage<T>(Backing<T>);

enum Backing<T> {
    Owned {
        values: RefCell<Rc<[T]>>,
        version: Cell<u64>,
    },
    Projection(Box<dyn ProjectedStorage<T>>),
}

trait ProjectedStorage<T> {
    fn values(&self) -> Rc<[T]>;
    fn len(&self) -> usize;
    fn version(&self) -> u64;
    fn allocation_id(&self) -> *const ();
    fn source(&self) -> Rc<dyn Any>;
    fn write(&self, update: &mut dyn FnMut(&mut [T])) -> Result<()>;
    fn bump_version(&self) -> Result<()>;
}

type Snapshot<T> = (u64, Rc<[T]>);

struct Projection<T, U> {
    source: Rc<Storage<T>>,
    len: usize,
    read: fn(&[T]) -> Vec<U>,
    assign: fn(&mut [T], &[U]),
    cache: RefCell<Option<Snapshot<U>>>,
}

impl<T: Copy + 'static, U: Copy> ProjectedStorage<U> for Projection<T, U> {
    fn values(&self) -> Rc<[U]> {
        let version = self.version();
        let mut cache = self.cache.borrow_mut();
        if let Some((_, values)) = cache.as_ref().filter(|(saved, _)| *saved == version) {
            return values.clone();
        }
        let values: Rc<[U]> = (self.read)(&self.source.values()).into();
        debug_assert_eq!(values.len(), self.len);
        *cache = Some((version, values.clone()));
        values
    }

    fn len(&self) -> usize {
        self.len
    }

    fn version(&self) -> u64 {
        self.source.version()
    }

    fn allocation_id(&self) -> *const () {
        self.source.allocation_id()
    }

    fn source(&self) -> Rc<dyn Any> {
        self.source.clone()
    }

    fn write(&self, update: &mut dyn FnMut(&mut [U])) -> Result<()> {
        self.source.write(|source| {
            let mut projected = (self.read)(source);
            update(&mut projected);
            (self.assign)(source, &projected);
        })
    }

    fn bump_version(&self) -> Result<()> {
        self.source.bump_version()
    }
}

impl<T: Copy + 'static> Storage<T> {
    pub(super) fn new(values: Rc<[T]>) -> Rc<Self> {
        Rc::new(Self(Backing::Owned {
            values: RefCell::new(values),
            version: Cell::new(0),
        }))
    }

    /// Reinterprets the whole allocation with a different scalar representation.
    /// Each projection shares the root allocation identity and version counter.
    pub(super) fn project<U: Copy + 'static>(
        self: &Rc<Self>,
        len: usize,
        read: fn(&[T]) -> Vec<U>,
        assign: fn(&mut [T], &[U]),
    ) -> Rc<Storage<U>> {
        Rc::new(Storage(Backing::Projection(Box::new(Projection {
            source: self.clone(),
            len,
            read,
            assign,
            cache: RefCell::new(None),
        }))))
    }

    pub(super) fn projection_source<U: Copy + 'static>(&self) -> Option<Rc<Storage<U>>> {
        match &self.0 {
            Backing::Projection(projection) => projection.source().downcast().ok(),
            Backing::Owned { .. } => None,
        }
    }

    pub(super) fn values(&self) -> Rc<[T]> {
        match &self.0 {
            Backing::Owned { values, .. } => values.borrow().clone(),
            Backing::Projection(projection) => projection.values(),
        }
    }

    pub(super) fn len(&self) -> usize {
        match &self.0 {
            Backing::Owned { values, .. } => values.borrow().len(),
            Backing::Projection(projection) => projection.len(),
        }
    }

    /// Grows the allocation before an output write, keeping existing views valid.
    pub(super) fn grow(&self, len: usize, fill: T) -> Result<()> {
        if len <= self.len() {
            return Ok(());
        }
        let Backing::Owned { values, .. } = &self.0 else {
            return Err(Error::InvalidArgument(
                "cannot grow storage through a dtype projection",
            ));
        };
        let mut grown = Vec::new();
        grown
            .try_reserve_exact(len)
            .map_err(|_| Error::InvalidArgument("cannot allocate tensor storage"))?;
        grown.extend_from_slice(&values.borrow());
        grown.resize(len, fill);
        values.replace(grown.into());
        Ok(())
    }

    pub(super) fn version(&self) -> u64 {
        match &self.0 {
            Backing::Owned { version, .. } => version.get(),
            Backing::Projection(projection) => projection.version(),
        }
    }

    pub(super) fn allocation_id(&self) -> *const () {
        match &self.0 {
            Backing::Owned { .. } => std::ptr::from_ref(self).cast(),
            Backing::Projection(projection) => projection.allocation_id(),
        }
    }

    pub(super) fn write(&self, mut update: impl FnMut(&mut [T])) -> Result<()> {
        match &self.0 {
            Backing::Owned { values, .. } => {
                self.bump_version()?;
                update(Rc::make_mut(&mut values.borrow_mut()));
                Ok(())
            }
            Backing::Projection(projection) => projection.write(&mut update),
        }
    }

    pub(super) fn bump_version(&self) -> Result<()> {
        match &self.0 {
            Backing::Owned { version, .. } => {
                let next = version
                    .get()
                    .checked_add(1)
                    .ok_or(Error::InvalidArgument("tensor version counter overflow"))?;
                version.set(next);
                Ok(())
            }
            Backing::Projection(projection) => projection.bump_version(),
        }
    }
}

pub(super) trait Versioned {
    fn version(&self) -> u64;
}

impl<T: Copy + 'static> Versioned for Storage<T> {
    fn version(&self) -> u64 {
        Storage::version(self)
    }
}

#[derive(Clone)]
pub(super) struct SavedVersion {
    storage: Rc<dyn Versioned>,
    version: u64,
}

impl SavedVersion {
    pub(super) fn new<V: Versioned + 'static>(storage: &Rc<V>) -> Self {
        Self {
            storage: storage.clone(),
            version: storage.version(),
        }
    }

    pub(super) fn check(&self) -> Result<()> {
        let actual = self.storage.version();
        if self.version != actual {
            return Err(Error::ModifiedInPlace {
                expected: self.version,
                actual,
            });
        }
        Ok(())
    }
}
