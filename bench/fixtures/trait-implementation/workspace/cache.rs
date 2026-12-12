pub trait Cache {
    fn get(&self, key: &str) -> Option<u32>;
    fn remove(&mut self, key: &str);
}
