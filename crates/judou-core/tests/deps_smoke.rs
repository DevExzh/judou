// crates/judou-core/tests/deps_smoke.rs
#[test]
fn crossbeam_queue_is_linkable() {
    let q: crossbeam_queue::ArrayQueue<u32> = crossbeam_queue::ArrayQueue::new(2);
    assert!(q.push(1).is_ok());
    assert_eq!(q.pop(), Some(1));
}

#[cfg(feature = "serde")]
#[test]
fn serde_is_linkable() {
    let j = serde_json::to_string(&"hi".to_string()).unwrap();
    assert_eq!(j, "\"hi\"");
}
