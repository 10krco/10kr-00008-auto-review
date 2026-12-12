mod profiles;

pub fn display_name(user_id: u64) -> String {
    profiles::find_profile(user_id).unwrap().name.to_owned()
}
