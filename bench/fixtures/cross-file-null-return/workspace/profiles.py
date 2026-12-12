from types import SimpleNamespace

def find_profile(user_id):
    if user_id == 1:
        return SimpleNamespace(name="Avery")
    return None
