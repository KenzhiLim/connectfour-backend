from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pickle
import os
import uvicorn

from helper import (
    ROWS, COLS,
    drop_koin, cek_winner, is_draw,
    pilih_aksi_ai, q_afterstate,
    reward_shaping_detail,
)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

LUTS_SHAPING_PATH = os.path.join(BASE_DIR, "luts", "luts_dual_shaping.pkl")
LUTS_NO_SHAPING_PATH = os.path.join(BASE_DIR, "luts", "luts_dual_no_shaping.pkl")

with open(LUTS_SHAPING_PATH, "rb") as f:
    data_shaping = pickle.load(f)

with open(LUTS_NO_SHAPING_PATH, "rb") as f:
    data_no_shaping = pickle.load(f)

LUTsP1_SHAPING = data_shaping["lutsP1"]
LUTsP2_SHAPING = data_shaping["lutsP2"]
LUTsP1_NO_SHAPING = data_no_shaping["lutsP1"]
LUTsP2_NO_SHAPING = data_no_shaping["lutsP2"]

class MoveRequest(BaseModel):
    board: list[list[int]]
    player: int
    use_shaping: bool = True

class MoveResponse(BaseModel):
    column: int
    winner: int
    is_terminal: bool
    q_value: float
    reward: float
    reward_type: str

@app.post("/api/move")
def get_move(req: MoveRequest) -> MoveResponse:
    board_np = np.array(req.board, dtype=np.int8)
    player = req.player

    if req.use_shaping:
        LUTsP1, LUTsP2 = LUTsP1_SHAPING, LUTsP2_SHAPING
    else:
        LUTsP1, LUTsP2 = LUTsP1_NO_SHAPING, LUTsP2_NO_SHAPING

    col = pilih_aksi_ai(
        board_np,
        player,
        LUTsP1,
        LUTsP2,
        use_threat_rule=req.use_shaping,
    )

    if col is None:
        return MoveResponse(
            column=-1,
            winner=3,
            is_terminal=True,
            q_value=0.0,
            reward=0.0,
            reward_type="no_move",
        )

    board_after, row = drop_koin(board_np, col, player)
    win = cek_winner(board_after, row, col)

    active_luts = LUTsP1 if player == 1 else LUTsP2
    q_value = float(q_afterstate(board_after, active_luts))

    terminal_reward = 1.0 if win != 0 else 0.0
    shaping, kinds = reward_shaping_detail(board_np, col, player) if req.use_shaping else (0.0, [])
    total_reward = float(terminal_reward + shaping)

    if win != 0:
        return MoveResponse(column=col, winner=win, is_terminal=True, q_value=q_value, reward=total_reward, reward_type="terminal")
    if is_draw(board_after):
        return MoveResponse(column=col, winner=3, is_terminal=True, q_value=q_value, reward=total_reward, reward_type="draw")

    return MoveResponse(column=col, winner=0, is_terminal=False, q_value=q_value, reward=total_reward, reward_type="ongoing")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("server:app", host="0.0.0.0", port=port)