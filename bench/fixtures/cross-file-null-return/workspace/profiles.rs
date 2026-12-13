pub struct Profile { pub name: &'static str }

pub fn find_profile(user_id: u64) -> Option<Profile> {
    if user_id != 1 { return None; }
    Some(Profile { name: "Avery" })
}
