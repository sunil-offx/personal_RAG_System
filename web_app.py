"""
Backward-compatible Streamlit entrypoint.
Run with: streamlit run web_app.py
"""

from ui.app import main
from ui.auth import authenticate_user, check_is_admin, create_user, hash_password
from ui.persistence import (
    check_room_exists,
    create_room,
    delete_room_db,
    load_rooms,
    load_student_analytics,
    load_users,
)

__all__ = [
    "main",
    "authenticate_user",
    "check_is_admin",
    "create_user",
    "hash_password",
    "create_room",
    "delete_room_db",
    "load_rooms",
    "check_room_exists",
    "load_users",
    "load_student_analytics",
]

if __name__ == "__main__":
    main()
