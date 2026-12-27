
import streamlit as st
import sqlite3
import hashlib
import hmac
import secrets
from pathlib import Path

# Separate database for user accounts
AUTH_DB = Path(__file__).resolve().parent / "users.db"


def init_auth_db():
    """Create the user table if it does not exist."""
    with sqlite3.connect(AUTH_DB) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL COLLATE NOCASE,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


def hash_password(password, salt=None):
    """Hash a password with a unique salt."""
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        310_000
    ).hex()
    return digest, salt


def register_user(full_name, email, password):
    """Register a user. Return (success, message)."""
    full_name = full_name.strip()
    email = email.strip().lower()

    if not full_name or not email or not password:
        return False, "Please fill in every field."

    if "@" not in email or "." not in email.rsplit("@", 1)[-1]:
        return False, "Enter a valid email address."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    password_hash, salt = hash_password(password)

    try:
        with sqlite3.connect(AUTH_DB) as conn:
            conn.execute(
                """
                INSERT INTO users (email, full_name, password_hash, salt)
                VALUES (?, ?, ?, ?)
                """,
                (email, full_name, password_hash, salt)
            )
            conn.commit()
        return True, "Account created successfully. You can now log in."

    except sqlite3.IntegrityError:
        return False, "An account with this email already exists."


def authenticate_user(email, password):
    """Check the submitted credentials against the database."""
    email = email.strip().lower()

    with sqlite3.connect(AUTH_DB) as conn:
        row = conn.execute(
            """
            SELECT id, email, full_name, password_hash, salt
            FROM users
            WHERE email = ? COLLATE NOCASE
            """,
            (email,)
        ).fetchone()

    if not row:
        return None

    user_id, stored_email, full_name, saved_hash, salt = row
    submitted_hash, _ = hash_password(password, salt)

    if hmac.compare_digest(submitted_hash, saved_hash):
        return {
            "id": user_id,
            "email": stored_email,
            "full_name": full_name
        }

    return None


def show_login():
    """Show login/register UI. Return True only for an authenticated user."""
    init_auth_db()

    if "authenticated_user" not in st.session_state:
        st.session_state.authenticated_user = None

    # Login page styling
    st.markdown("""
    <style>
    [data-testid="stSidebar"] {display: none;}
    header[data-testid="stHeader"] {background: transparent;}
    .stApp {
        background:
            linear-gradient(135deg, rgba(5, 55, 53, .20), rgba(2, 37, 42, .52)),
            url("https://images.unsplash.com/photo-1511497584788-876760111969?auto=format&fit=crop&w=2200&q=90")
            center / cover fixed;
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 1100px;
        padding-top: 2rem;
    }
    .login-panel {
        background: rgba(235, 251, 249, .88);
        border: 1px solid rgba(255,255,255,.72);
        border-radius: 24px;
        padding: 30px 34px;
        box-shadow: 0 20px 60px rgba(0,35,36,.24);
        backdrop-filter: blur(18px);
    }
    .brand {
        color: #006b65;
        font-size: 30px;
        font-weight: 800;
        letter-spacing: -1px;
        margin-bottom: 18px;
    }
    .brand small {
        display: block;
        color: #527e82;
        font-size: 13px;
        font-weight: 500;
        letter-spacing: 1px;
        margin-top: 4px;
    }
    .login-heading {
        color: #123f40;
        font-size: 32px;
        font-weight: 750;
        margin-bottom: 4px;
    }
    .login-subtitle {
        color: #52777c;
        margin-bottom: 20px;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #00645e, #004843);
        color: white;
        border: 0;
        border-radius: 30px;
        min-height: 48px;
        font-weight: 700;
        width: 100%;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #003c39;
        color: white;
        border: 0;
    }
    div[data-testid="stTextInput"] input {
        border-radius: 24px;
        background: rgba(255,255,255,.96);
        min-height: 44px;
    }
    .login-footer {
        color: #52777c;
        text-align: center;
        font-size: 13px;
        padding-top: 14px;
    }
    </style>
    """, unsafe_allow_html=True)

    # If already signed in, no need to show the login form
    if st.session_state.authenticated_user:
        return True

    left_space, form_col, right_space = st.columns([0.7, 1.15, 0.7])

    with form_col:
        st.markdown('<div class="login-panel">', unsafe_allow_html=True)
        st.markdown(
            '<div class="brand">⛰️ TripGenius AI'
            '<small>YOUR NEXT ADVENTURE STARTS HERE</small></div>',
            unsafe_allow_html=True
        )

        mode = st.radio(
            "Account",
            ["Login", "Create account"],
            horizontal=True,
            label_visibility="collapsed",
            key="auth_mode"
        )

        if mode == "Login":
            st.markdown(
                '<div class="login-heading">Welcome 👋</div>'
                '<div class="login-subtitle">Log in to plan your next adventure</div>',
                unsafe_allow_html=True
            )

            with st.form("login_form"):
                email = st.text_input("Email", placeholder="you@example.com")
                password = st.text_input(
                    "Password", type="password",
                    placeholder="Enter your password"
                )
                submitted = st.form_submit_button(
                    "Login  →", type="primary", use_container_width=True
                )

            if submitted:
                if not email.strip() or not password:
                    st.error("Enter your email and password.")
                else:
                    user = authenticate_user(email, password)
                    if user:
                        st.session_state.authenticated_user = user
                        st.session_state.trip_plan = None
                        st.rerun()
                    else:
                        st.error("Incorrect email or password.")

        else:
            st.markdown(
                '<div class="login-heading">Join the journey ✨</div>'
                '<div class="login-subtitle">Create your TripGenius account</div>',
                unsafe_allow_html=True
            )

            with st.form("register_form"):
                full_name = st.text_input("Full name", placeholder="Your name")
                email = st.text_input("Email", placeholder="you@example.com")
                password = st.text_input(
                    "Create password", type="password",
                    placeholder="At least 8 characters"
                )
                confirm = st.text_input(
                    "Confirm password", type="password",
                    placeholder="Re-enter password"
                )
                submitted = st.form_submit_button(
                    "Create account  →",
                    type="primary",
                    use_container_width=True
                )

            if submitted:
                if password != confirm:
                    st.error("Passwords do not match.")
                else:
                    ok, message = register_user(full_name, email, password)
                    if ok:
                        st.success(message)
                    else:
                        st.error(message)

        st.markdown(
            '<div class="login-footer">'
            'Plan smarter. Travel better. 🌿'
            '</div>',
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

    return False


def logout():
    """Clear the current login session."""
    st.session_state.authenticated_user = None
    st.session_state.trip_plan = None
    st.rerun()
