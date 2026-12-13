mod cache;
use cache::Cache;
use std::collections::HashMap;

impl Cache for HashMap<String, u32> {
    fn get(&self, key: &str) -> Option<u32> {
        HashMap::get(self, key).copied()
    }
}
