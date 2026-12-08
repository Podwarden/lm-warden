//! The engine port pool, a port of `PortAllocator` (`app/runtime/port_alloc.py`): ports
//! `start..=end` handed out lowest first; a released port goes back to the *front* of the
//! free list, so the next allocation reuses it (LIFO); releasing a port that is not in use
//! changes nothing.

use std::collections::{HashSet, VecDeque};
use std::fmt;

/// The first port of the subprocess range (`PortAllocator`'s default `start`).
pub const PORT_RANGE_START: u16 = 10000;
/// The last port of the subprocess range, inclusive (`PortAllocator`'s default `end`).
pub const PORT_RANGE_END: u16 = 10999;

/// Every port of the range is in use (`PortExhausted` in Python). Its text is the one the
/// Python exception carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortExhausted;

impl fmt::Display for PortExhausted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("no free ports in subprocess range")
    }
}

impl std::error::Error for PortExhausted {}

/// The ports `start..=end`, free or in use.
#[derive(Debug)]
pub struct PortPool {
    free: VecDeque<u16>,
    used: HashSet<u16>,
}

impl PortPool {
    /// A pool of `start..=end`, all free (`PortPool::new(10000, 10999)` is the app's).
    pub fn new(start: u16, end: u16) -> Self {
        Self {
            free: (start..=end).collect(),
            used: HashSet::new(),
        }
    }

    /// The lowest free port (or the last one released), now in use.
    pub fn allocate(&mut self) -> Result<u16, PortExhausted> {
        let port = self.free.pop_front().ok_or(PortExhausted)?;
        self.used.insert(port);
        Ok(port)
    }

    /// Hands `port` back to the front of the free list; a port not in use is ignored.
    pub fn release(&mut self, port: u16) {
        if self.used.remove(&port) {
            self.free.push_front(port);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // tests/unit/runtime/test_port_alloc.py::test_allocate_and_release
    #[test]
    fn allocate_and_release() {
        let mut p = PortPool::new(10000, 10003);
        let a = p.allocate().unwrap();
        let b = p.allocate().unwrap();
        assert_ne!(a, b);
        assert!((10000..=10003).contains(&a));
        p.release(a);
        let c = p.allocate().unwrap();
        assert_eq!(c, a, "reuses the freed port");
    }

    // tests/unit/runtime/test_port_alloc.py::test_exhaustion_raises
    #[test]
    fn exhaustion_errors_with_the_python_text() {
        let mut p = PortPool::new(10000, 10001);
        p.allocate().unwrap();
        p.allocate().unwrap();
        let err = p.allocate().unwrap_err();
        assert_eq!(err, PortExhausted);
        assert_eq!(err.to_string(), "no free ports in subprocess range");
    }

    #[test]
    fn the_app_range_is_10000_to_10999_inclusive_lowest_first() {
        let mut p = PortPool::new(PORT_RANGE_START, PORT_RANGE_END);
        let got: Vec<u16> = (0..1000).map(|_| p.allocate().unwrap()).collect();
        assert_eq!(got, (10000..=10999).collect::<Vec<u16>>());
        assert_eq!(p.allocate(), Err(PortExhausted));
    }

    #[test]
    fn released_ports_are_reused_last_in_first_out() {
        let mut p = PortPool::new(10000, 10009);
        for _ in 0..5 {
            p.allocate().unwrap();
        }
        p.release(10001);
        p.release(10003);
        assert_eq!(p.allocate(), Ok(10003));
        assert_eq!(p.allocate(), Ok(10001));
        assert_eq!(p.allocate(), Ok(10005));
    }

    #[test]
    fn releasing_a_port_not_in_use_is_a_no_op() {
        let mut p = PortPool::new(10000, 10002);
        p.release(10001); // free, never allocated
        p.release(20000); // outside the range
        assert_eq!(p.allocate(), Ok(10000));
        p.release(10000);
        p.release(10000); // a double release does not hand the port out twice
        assert_eq!(p.allocate(), Ok(10000));
        assert_eq!(p.allocate(), Ok(10001));
        assert_eq!(p.allocate(), Ok(10002));
        assert_eq!(p.allocate(), Err(PortExhausted));
    }
}
