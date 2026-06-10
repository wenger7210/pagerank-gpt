from __future__ import annotations

import datetime as dt
import hashlib
import os
import re
import shutil
import sqlite3
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

APP_TITLE = "우리 반 그림 좋아요 PageRank"
DATA_DIR = Path(os.environ.get("PAGERANK_APP_DATA_DIR", "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "pagerank_class.db"
MAX_UPLOAD_MB = 5
ALLOWED_TYPES = ["png", "jpg", "jpeg", "webp"]


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def connect_db() -> sqlite3.Connection:
    ensure_dirs()
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db() -> None:
    with connect_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nickname TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS artworks (
                user_id INTEGER PRIMARY KEY,
                filename TEXT NOT NULL,
                original_name TEXT,
                uploaded_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS likes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                liker_id INTEGER NOT NULL,
                liked_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(liker_id, liked_id),
                CHECK(liker_id <> liked_id),
                FOREIGN KEY(liker_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY(liked_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()


def clean_nickname(nickname: str) -> str:
    nickname = re.sub(r"\s+", " ", nickname.strip())
    nickname = nickname[:20]
    return nickname


def get_or_create_user(nickname: str) -> sqlite3.Row:
    nickname = clean_nickname(nickname)
    if not nickname:
        raise ValueError("닉네임을 입력해 주세요.")
    with connect_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE nickname = ?", (nickname,)).fetchone()
        if row:
            return row
        conn.execute(
            "INSERT INTO users (nickname, created_at) VALUES (?, ?)",
            (nickname, now_iso()),
        )
        conn.commit()
        return conn.execute("SELECT * FROM users WHERE nickname = ?", (nickname,)).fetchone()


def get_current_user() -> sqlite3.Row | None:
    user_id = st.session_state.get("user_id")
    if not user_id:
        return None
    with connect_db() as conn:
        return conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def get_users_df() -> pd.DataFrame:
    with connect_db() as conn:
        rows = conn.execute(
            """
            SELECT u.id, u.nickname, u.created_at,
                   a.filename, a.original_name, a.uploaded_at
            FROM users u
            LEFT JOIN artworks a ON u.id = a.user_id
            ORDER BY u.nickname COLLATE NOCASE
            """
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def get_artworks_df() -> pd.DataFrame:
    with connect_db() as conn:
        rows = conn.execute(
            """
            SELECT u.id AS user_id, u.nickname, a.filename, a.original_name, a.uploaded_at
            FROM artworks a
            JOIN users u ON u.id = a.user_id
            ORDER BY a.uploaded_at DESC
            """
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def get_edges_df() -> pd.DataFrame:
    with connect_db() as conn:
        rows = conn.execute(
            """
            SELECT l.id, liker.nickname AS 누른_학생, liked.nickname AS 받은_학생, l.created_at AS 시간
            FROM likes l
            JOIN users liker ON liker.id = l.liker_id
            JOIN users liked ON liked.id = l.liked_id
            ORDER BY l.created_at DESC
            """
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def get_old_artwork_filename(user_id: int) -> str | None:
    with connect_db() as conn:
        row = conn.execute("SELECT filename FROM artworks WHERE user_id = ?", (user_id,)).fetchone()
    return row["filename"] if row else None


def save_uploaded_image(user_id: int, uploaded_file) -> tuple[bool, str]:
    raw = uploaded_file.getvalue()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        return False, f"파일 크기는 {MAX_UPLOAD_MB}MB 이하로 올려 주세요."

    try:
        img = Image.open(BytesIO(raw))
        img = ImageOps.exif_transpose(img)
        img.verify()
        img = Image.open(BytesIO(raw))
        img = ImageOps.exif_transpose(img)
    except Exception:
        return False, "이미지 파일을 읽을 수 없습니다. PNG, JPG, JPEG, WEBP 파일을 사용해 주세요."

    # 투명 배경 이미지는 흰 배경으로 합성합니다.
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        background.alpha_composite(img)
        img = background.convert("RGB")
    else:
        img = img.convert("RGB")

    img.thumbnail((1200, 1200))
    digest = hashlib.sha256(raw + str(user_id).encode("utf-8") + now_iso().encode("utf-8")).hexdigest()[:16]
    filename = f"artwork_{user_id}_{digest}.jpg"
    path = UPLOAD_DIR / filename
    img.save(path, format="JPEG", quality=90, optimize=True)

    old_filename = get_old_artwork_filename(user_id)
    with connect_db() as conn:
        conn.execute(
            """
            INSERT INTO artworks (user_id, filename, original_name, uploaded_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                filename = excluded.filename,
                original_name = excluded.original_name,
                uploaded_at = excluded.uploaded_at
            """,
            (user_id, filename, uploaded_file.name, now_iso()),
        )
        conn.commit()

    if old_filename and old_filename != filename:
        old_path = UPLOAD_DIR / old_filename
        if old_path.exists():
            old_path.unlink(missing_ok=True)
    return True, "그림이 업로드되었습니다."


def has_like(liker_id: int, liked_id: int) -> bool:
    with connect_db() as conn:
        row = conn.execute(
            "SELECT 1 FROM likes WHERE liker_id = ? AND liked_id = ?",
            (liker_id, liked_id),
        ).fetchone()
    return row is not None


def toggle_like(liker_id: int, liked_id: int) -> str:
    if liker_id == liked_id:
        return "자기 자신의 그림에는 좋아요를 누를 수 없습니다."
    with connect_db() as conn:
        row = conn.execute(
            "SELECT id FROM likes WHERE liker_id = ? AND liked_id = ?",
            (liker_id, liked_id),
        ).fetchone()
        if row:
            conn.execute("DELETE FROM likes WHERE id = ?", (row["id"],))
            conn.commit()
            return "좋아요를 취소했습니다."
        conn.execute(
            "INSERT INTO likes (liker_id, liked_id, created_at) VALUES (?, ?, ?)",
            (liker_id, liked_id, now_iso()),
        )
        conn.commit()
        return "좋아요를 기록했습니다."


def build_matrices() -> tuple[list[int], list[str], np.ndarray, np.ndarray, np.ndarray]:
    users = get_users_df()
    if users.empty:
        return [], [], np.array([[]]), np.array([[]]), np.array([])
    user_ids = users["id"].astype(int).tolist()
    nicknames = users["nickname"].astype(str).tolist()
    index = {user_id: i for i, user_id in enumerate(user_ids)}
    n = len(user_ids)

    A = np.zeros((n, n), dtype=int)
    with connect_db() as conn:
        rows = conn.execute("SELECT liker_id, liked_id FROM likes").fetchall()
    for row in rows:
        liker_id = int(row["liker_id"])
        liked_id = int(row["liked_id"])
        if liker_id in index and liked_id in index:
            A[index[liker_id], index[liked_id]] += 1

    P = A.astype(float)
    for i in range(n):
        row_sum = P[i].sum()
        if row_sum > 0:
            P[i] = P[i] / row_sum
        else:
            # 좋아요를 누르지 않은 학생은 모든 학생에게 같은 확률로 이동한다고 가정합니다.
            P[i] = np.ones(n) / n

    ranks = pagerank(P)
    return user_ids, nicknames, A, P, ranks


def pagerank(P: np.ndarray, damping: float = 0.85, max_iter: int = 100, tol: float = 1e-12) -> np.ndarray:
    n = P.shape[0]
    if n == 0:
        return np.array([])
    r = np.ones(n) / n
    teleport = np.ones(n) * (1 - damping) / n
    for _ in range(max_iter):
        new_r = teleport + damping * (r @ P)
        if np.linalg.norm(new_r - r, 1) < tol:
            r = new_r
            break
        r = new_r
    total = r.sum()
    return r / total if total else r


def matrix_download_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=True).encode("utf-8-sig")


def get_admin_pin() -> str:
    pin = os.environ.get("ADMIN_PIN", "")
    try:
        pin = st.secrets.get("ADMIN_PIN", pin)
    except Exception:
        pass
    return str(pin)


def reset_all_data() -> None:
    with connect_db() as conn:
        conn.execute("DELETE FROM likes")
        conn.execute("DELETE FROM artworks")
        conn.execute("DELETE FROM users")
        conn.commit()
    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for key in ["user_id", "nickname"]:
        if key in st.session_state:
            del st.session_state[key]


def render_sidebar() -> sqlite3.Row | None:
    st.sidebar.title("입장")
    current_user = get_current_user()
    if current_user:
        st.sidebar.success(f"현재 닉네임: {current_user['nickname']}")
        if st.sidebar.button("로그아웃"):
            del st.session_state["user_id"]
            st.rerun()
        return current_user

    with st.sidebar.form("login_form"):
        nickname = st.text_input("닉네임", max_chars=20, placeholder="예: 감자, 민트, A01")
        submitted = st.form_submit_button("입장하기")
    if submitted:
        try:
            user = get_or_create_user(nickname)
            st.session_state["user_id"] = int(user["id"])
            st.rerun()
        except ValueError as exc:
            st.sidebar.error(str(exc))
        except sqlite3.IntegrityError:
            st.sidebar.error("이미 사용 중인 닉네임입니다. 다른 닉네임을 사용해 주세요.")
    return None


def render_upload_tab(current_user: sqlite3.Row) -> None:
    st.subheader("1. 내 그림 업로드")
    st.write("한 닉네임에 그림 1개를 연결합니다. 다시 업로드하면 기존 그림은 새 그림으로 교체됩니다.")
    uploaded_file = st.file_uploader(
        "그림 파일 선택",
        type=ALLOWED_TYPES,
        accept_multiple_files=False,
        help=f"{', '.join(ALLOWED_TYPES).upper()} 형식, {MAX_UPLOAD_MB}MB 이하",
    )
    if uploaded_file is not None:
        st.image(uploaded_file, caption="업로드 미리보기", use_container_width=True)
        if st.button("이 그림으로 등록하기", type="primary"):
            ok, message = save_uploaded_image(int(current_user["id"]), uploaded_file)
            if ok:
                st.success(message)
                st.rerun()
            else:
                st.error(message)

    artworks = get_artworks_df()
    mine = artworks[artworks["user_id"] == int(current_user["id"])] if not artworks.empty else pd.DataFrame()
    if not mine.empty:
        filename = mine.iloc[0]["filename"]
        path = UPLOAD_DIR / filename
        st.markdown("#### 현재 등록된 내 그림")
        if path.exists():
            st.image(str(path), caption=current_user["nickname"], use_container_width=False)
        else:
            st.warning("이미지 파일을 찾을 수 없습니다. 다시 업로드해 주세요.")


def render_board_tab(current_user: sqlite3.Row) -> None:
    st.subheader("2. 친구 그림 보고 좋아요 누르기")
    artworks = get_artworks_df()
    if artworks.empty:
        st.info("아직 업로드된 그림이 없습니다.")
        return

    current_id = int(current_user["id"])
    others = artworks[artworks["user_id"] != current_id]
    if others.empty:
        st.info("다른 학생의 그림이 올라오면 좋아요를 누를 수 있습니다.")
        return

    cols = st.columns(3)
    for idx, row in others.reset_index(drop=True).iterrows():
        col = cols[idx % 3]
        liked_id = int(row["user_id"])
        with col:
            st.markdown(f"**{row['nickname']}**")
            img_path = UPLOAD_DIR / str(row["filename"])
            if img_path.exists():
                st.image(str(img_path), use_container_width=True)
            else:
                st.warning("이미지 파일 없음")
            liked = has_like(current_id, liked_id)
            label = "좋아요 취소" if liked else "좋아요"
            if st.button(label, key=f"like_{liked_id}"):
                message = toggle_like(current_id, liked_id)
                st.toast(message)
                st.rerun()


def render_result_tab() -> None:
    st.subheader("3. 좋아요 기록과 행렬 데이터")
    user_ids, nicknames, A, P, ranks = build_matrices()
    n = len(nicknames)
    if n == 0:
        st.info("아직 참여한 학생이 없습니다.")
        return

    users = get_users_df()
    artworks = get_artworks_df()
    edges = get_edges_df()

    c1, c2, c3 = st.columns(3)
    c1.metric("입장 학생 수", len(users))
    c2.metric("그림 업로드 수", len(artworks))
    c3.metric("좋아요 기록 수", len(edges))

    with st.expander("행렬 해석 보기", expanded=True):
        st.markdown(
            r"""
            - 인접행렬 \(A\): **행 = 좋아요를 누른 학생**, **열 = 좋아요를 받은 학생**입니다.
            - 전이행렬 \(P\): 각 행을 그 행의 합으로 나누어 만듭니다. 즉, 한 학생이 누른 좋아요가 어디로 향하는지의 비율입니다.
            - 이 앱은 행 확률 행렬을 사용하므로 각 행의 합이 1이 되도록 계산하고, PageRank는 \(r_{t+1}=r_tP\) 방식으로 반복 계산합니다.
            - 아무에게도 좋아요를 누르지 않은 학생의 행은 모든 학생에게 같은 확률로 이동한다고 가정합니다.
            """
        )

    A_df = pd.DataFrame(A, index=nicknames, columns=nicknames)
    P_df = pd.DataFrame(P, index=nicknames, columns=nicknames).round(3)
    score_df = pd.DataFrame(
        {
            "닉네임": nicknames,
            "PageRank": np.round(ranks, 6),
            "비율(%)": np.round(ranks * 100, 2),
            "받은 좋아요 수": A.sum(axis=0).astype(int),
            "누른 좋아요 수": A.sum(axis=1).astype(int),
        }
    ).sort_values("PageRank", ascending=False, ignore_index=True)

    st.markdown("#### 누가 누구에게 좋아요를 눌렀는가")
    if edges.empty:
        st.info("아직 좋아요 기록이 없습니다.")
    else:
        st.dataframe(edges[["누른_학생", "받은_학생", "시간"]], use_container_width=True, hide_index=True)
        st.download_button(
            "좋아요 기록 CSV 다운로드",
            data=edges.to_csv(index=False).encode("utf-8-sig"),
            file_name="likes_log.csv",
            mime="text/csv",
        )

    st.markdown("#### 인접행렬 A")
    st.dataframe(A_df, use_container_width=True)
    st.download_button(
        "인접행렬 CSV 다운로드",
        data=matrix_download_bytes(A_df),
        file_name="adjacency_matrix.csv",
        mime="text/csv",
    )

    st.markdown("#### 전이행렬 P")
    st.dataframe(P_df, use_container_width=True)
    st.download_button(
        "전이행렬 CSV 다운로드",
        data=matrix_download_bytes(P_df),
        file_name="transition_matrix.csv",
        mime="text/csv",
    )

    st.markdown("#### PageRank 결과")
    st.dataframe(score_df, use_container_width=True, hide_index=True)
    chart_df = score_df.set_index("닉네임")[["PageRank"]]
    st.bar_chart(chart_df)
    st.download_button(
        "PageRank 결과 CSV 다운로드",
        data=score_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="pagerank_scores.csv",
        mime="text/csv",
    )


def render_admin_tab() -> None:
    st.subheader("교사용 관리")
    admin_pin = get_admin_pin()
    if not admin_pin:
        st.info("관리자 기능을 사용하려면 환경변수 또는 Streamlit secrets에 ADMIN_PIN을 설정해 주세요.")
        return
    pin = st.text_input("관리자 PIN", type="password")
    if pin != admin_pin:
        st.warning("PIN을 입력하면 관리 기능이 열립니다.")
        return

    st.success("관리자 모드입니다.")
    st.write("수업이 끝난 뒤에는 학생 닉네임, 그림, 좋아요 기록을 삭제할 수 있습니다.")
    confirm = st.text_input("초기화하려면 RESET을 입력하세요.")
    if st.button("전체 데이터 초기화", type="primary", disabled=(confirm != "RESET")):
        reset_all_data()
        st.success("전체 데이터를 초기화했습니다.")
        st.rerun()


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🎨", layout="wide")
    init_db()

    st.title("🎨 우리 반 그림 좋아요 PageRank")
    st.caption("닉네임으로 입장하고, 그림을 올린 뒤, 친구 그림에 좋아요를 눌러 인접행렬·전이행렬·PageRank를 확인합니다.")

    current_user = render_sidebar()
    if current_user is None:
        st.info("왼쪽 사이드바에서 닉네임을 입력하고 입장해 주세요.")
        st.markdown(
            """
            **수업 안내**
            1. 실명 대신 닉네임을 사용합니다.
            2. 얼굴 사진이나 개인정보가 담긴 이미지는 올리지 않습니다.
            3. 좋아요는 수학 모델링을 위한 데이터이며, 실제 인기투표가 아닙니다.
            """
        )
        return

    tab1, tab2, tab3, tab4 = st.tabs(["내 그림", "게시판", "행렬·PageRank", "교사용"])
    with tab1:
        render_upload_tab(current_user)
    with tab2:
        render_board_tab(current_user)
    with tab3:
        render_result_tab()
    with tab4:
        render_admin_tab()


if __name__ == "__main__":
    main()
