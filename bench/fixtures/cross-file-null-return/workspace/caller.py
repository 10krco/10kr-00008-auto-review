from profiles import find_profile

def display_name(user_id):
    return find_profile(user_id).name
