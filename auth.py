import os
import sqlite3

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)


# ============================================================
# DATABASE PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATABASE_PATH = os.path.join(
    BASE_DIR,
    "database",
    "users.db"
)


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_db_connection():
    """
    Creates and returns a connection to the SQLite database.
    """

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    connection.row_factory = sqlite3.Row

    return connection


# ============================================================
# CREATE USER
# ============================================================

def create_user(
    full_name,
    email,
    username,
    password
):
    """
    Creates a new user account.

    Returns:
        (True, success_message)
        (False, error_message)
    """

    full_name = full_name.strip()
    email = email.strip().lower()
    username = username.strip()

    # --------------------------------------------------------
    # Validate fields
    # --------------------------------------------------------

    if not full_name:
        return False, "Full name is required."

    if not email:
        return False, "Email is required."

    if not username:
        return False, "Username is required."

    if not password:
        return False, "Password is required."

    if len(password) < 6:
        return False, (
            "Password must contain at least 6 characters."
        )

    connection = get_db_connection()

    try:

        # ----------------------------------------------------
        # Check existing email
        # ----------------------------------------------------

        existing_email = connection.execute(
            """
            SELECT id
            FROM users
            WHERE email = ?
            """,
            (email,)
        ).fetchone()

        if existing_email:

            return False, (
                "An account with this email already exists."
            )

        # ----------------------------------------------------
        # Check existing username
        # ----------------------------------------------------

        existing_username = connection.execute(
            """
            SELECT id
            FROM users
            WHERE username = ?
            """,
            (username,)
        ).fetchone()

        if existing_username:

            return False, (
                "This username is already taken."
            )

        # ----------------------------------------------------
        # Hash password
        # ----------------------------------------------------

        password_hash = generate_password_hash(
            password
        )

        # ----------------------------------------------------
        # Insert user
        # ----------------------------------------------------

        connection.execute(
            """
            INSERT INTO users
            (
                full_name,
                email,
                username,
                password
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                full_name,
                email,
                username,
                password_hash
            )
        )

        connection.commit()

        return True, (
            "Account created successfully."
        )

    except sqlite3.IntegrityError:

        connection.rollback()

        return False, (
            "Email or username already exists."
        )

    except Exception as e:

        connection.rollback()

        return False, (
            f"Unable to create account: {e}"
        )

    finally:

        connection.close()


# ============================================================
# AUTHENTICATE USER
# ============================================================

def authenticate_user(
    username,
    password
):
    """
    Checks login credentials.

    Returns:
        User row if valid.
        None if invalid.
    """

    username = username.strip()

    connection = get_db_connection()

    try:

        user = connection.execute(
            """
            SELECT *
            FROM users
            WHERE username = ?
               OR email = ?
            """,
            (
                username,
                username
            )
        ).fetchone()

        if user is None:

            return None

        # ----------------------------------------------------
        # Verify hashed password
        # ----------------------------------------------------

        if check_password_hash(
            user["password"],
            password
        ):

            return user

        return None

    finally:

        connection.close()


# ============================================================
# GET USER BY ID
# ============================================================

def get_user_by_id(
    user_id
):
    """
    Retrieves a user using their ID.
    """

    connection = get_db_connection()

    try:

        user = connection.execute(
            """
            SELECT id, full_name, email, username, created_at
            FROM users
            WHERE id = ?
            """,
            (user_id,)
        ).fetchone()

        return user

    finally:

        connection.close()


# ============================================================
# GET USER COUNT
# ============================================================

def get_user_count():
    """
    Returns the total number of registered users.
    """

    connection = get_db_connection()

    try:

        result = connection.execute(
            """
            SELECT COUNT(*) AS total
            FROM users
            """
        ).fetchone()

        return result["total"]

    finally:

        connection.close()