# ============================================================
# logger.py — Unified CSV Logger with Random IDs (with anchors)
# ============================================================
import csv
import os
import time
import uuid
from typing import Optional

LOGS_DIR = os.getenv("LOGS_DIR", str(os.path.join(os.path.dirname(__file__), "logs")))
os.makedirs(LOGS_DIR, exist_ok=True)


class SessionLogger:
    """
    CSV logger for turn-taking experiments.

    Event types (suggested, not enforced):
      session_start | session_end |
      user_end | user_final | robot_start | robot_end |
      repair | barge_in_cut | false_cutin | barge_in_success |
      backchannel_overlap | fallback | llm_ready
    """

    def __init__(self, run_mode: str):
        """
        Initialize a session logger.
        :param run_mode: "baseline" or "turntaking"
        """
        self.run_mode = (run_mode or "").lower().strip() or "turntaking"

        # Random participant/session IDs
        self.participant_id = f"P{str(uuid.uuid4())[:8]}"   # short random ID
        self.session_id = f"{self.participant_id}_{self.run_mode}"

        # CSV file path
        self.file_path = os.path.join(LOGS_DIR, f"{self.session_id}.csv")

        # Open file and write header
        self.file = open(self.file_path, mode="w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(
            self.file,
            fieldnames=[
                "timestamp_ms",
                "participant_id",
                "session_id",
                "run_mode",
                "turn_id",
                "event_type",            # user_final | robot_start | robot_end | barge_in_cut | false_cutin | ...
                "user_text",
                "bot_text",

                # Core timing
                "response_time_ms",
                "fto_ms",
                "user_turn_len_ms",
                "robot_turn_len_ms",

                # Turn-taking / interruptions
                "interrupt_flag",
                "barge_in_stop",
                "false_cutin_flag",
                "barge_in_success_flag",
                "overlap_prev_turn",

                # Backchannels / fallbacks
                "backchannel_overlap_flag",
                "fallback_flag",

                # Latency breakdowns
                "asr_final_latency_ms",
                "llm_latency_ms",
                "tts_latency_ms",

                # NEW speech anchors (absolute ms stamps)
                "user_stop_speech",      # first silent frame (acoustic end)
                "robot_start_speech",    # device/audio onset
            ],
        )
        self.writer.writeheader()
        self.turn_counter = 0

    def _ts(self) -> int:
        return int(time.time() * 1000)

    # --------------- Low-level primitive -----------------
    def log_event(
        self,
        event_type: str,
        user_text: Optional[str] = "",
        bot_text: Optional[str] = "",
        response_time_ms: Optional[int] = None,
        fto_ms: Optional[int] = None,
        user_turn_len_ms: Optional[int] = None,
        robot_turn_len_ms: Optional[int] = None,
        interrupt_flag: bool = False,
        overlap_prev_turn: Optional[int] = 0,
        barge_in_stop: Optional[int] = 0,
        false_cutin_flag: Optional[int] = 0,
        barge_in_success_flag: Optional[int] = 0,
        backchannel_overlap_flag: Optional[int] = 0,
        fallback_flag: Optional[int] = 0,
        asr_final_latency_ms: Optional[int] = None,
        llm_latency_ms: Optional[int] = None,
        tts_latency_ms: Optional[int] = None,
        # NEW preferred names (absolute timestamps in ms)
        user_stop_speech: Optional[int] = None,
        robot_start_speech: Optional[int] = None,
        # Backward-compat: allow legacy kw names and map them in
        **kwargs,
    ):
        """
        Write one event row into the CSV.

        Notes:
        - `user_stop_speech` and `robot_start_speech` are absolute ms timestamps.
        - For backward compatibility, you can still pass `user_stop_ms=` and `robot_start_ms=`;
          they'll be mapped into the new column names.
        """
        # Back-compat mapping: user_stop_ms → user_stop_speech, robot_start_ms → robot_start_speech
        if "user_stop_ms" in kwargs and user_stop_speech is None:
            user_stop_speech = kwargs.pop("user_stop_ms")
        if "robot_start_ms" in kwargs and robot_start_speech is None:
            robot_start_speech = kwargs.pop("robot_start_ms")
        # Ignore any other unexpected kwargs silently to avoid crashing callers.

        # Keep your original turn_counter behavior (increments on user_final and robot_start)
        if event_type in ("user_final", "robot_start"):
            self.turn_counter += 1

        row = {
            "timestamp_ms": self._ts(),
            "participant_id": self.participant_id,
            "session_id": self.session_id,
            "run_mode": self.run_mode,
            "turn_id": self.turn_counter,
            "event_type": event_type,

            "user_text": (user_text or "").strip(),
            "bot_text": (bot_text or "").strip(),

            "response_time_ms": "" if response_time_ms is None else response_time_ms,
            "fto_ms": "" if fto_ms is None else fto_ms,
            "user_turn_len_ms": "" if user_turn_len_ms is None else user_turn_len_ms,
            "robot_turn_len_ms": "" if robot_turn_len_ms is None else robot_turn_len_ms,

            "interrupt_flag": bool(interrupt_flag),
            "barge_in_stop": int(barge_in_stop or 0),
            "false_cutin_flag": int(false_cutin_flag or 0),
            "barge_in_success_flag": int(barge_in_success_flag or 0),
            "overlap_prev_turn": int(overlap_prev_turn or 0),

            "backchannel_overlap_flag": int(backchannel_overlap_flag or 0),
            "fallback_flag": int(fallback_flag or 0),

            "asr_final_latency_ms": "" if asr_final_latency_ms is None else asr_final_latency_ms,
            "llm_latency_ms": "" if llm_latency_ms is None else llm_latency_ms,
            "tts_latency_ms": "" if tts_latency_ms is None else tts_latency_ms,

            # NEW absolute speech anchors
            "user_stop_speech": "" if user_stop_speech is None else int(user_stop_speech),
            "robot_start_speech": "" if robot_start_speech is None else int(robot_start_speech),
        }
        self.writer.writerow(row)
        self.file.flush()

    # --------------- Convenience wrappers -----------------
    def log_robot_start(
        self,
        bot_text: str,
        fto_ms: Optional[int],
        overlap_prev_turn: int = 0,
        response_time_ms: Optional[int] = None,
        tts_latency_ms: Optional[int] = None,
        # NEW: allow passing anchors directly
        user_stop_speech: Optional[int] = None,
        robot_start_speech: Optional[int] = None,
        # Back-compat legacy names for callers already using them
        user_stop_ms: Optional[int] = None,
        robot_start_ms: Optional[int] = None,
    ):
        # Prefer explicit new names; fall back to legacy if provided
        if user_stop_speech is None:
            user_stop_speech = user_stop_ms
        if robot_start_speech is None:
            robot_start_speech = robot_start_ms

        self.log_event(
            event_type="robot_start",
            bot_text=bot_text,
            fto_ms=fto_ms,
            response_time_ms=response_time_ms if response_time_ms is not None else fto_ms,
            overlap_prev_turn=overlap_prev_turn,
            tts_latency_ms=tts_latency_ms,
            user_stop_speech=user_stop_speech,
            robot_start_speech=robot_start_speech,
        )

    def log_robot_end(self, robot_turn_len_ms: Optional[int]):
        self.log_event(event_type="robot_end", robot_turn_len_ms=robot_turn_len_ms)

    def log_user_final(
        self,
        user_text: str,
        user_turn_len_ms: Optional[int],
        asr_final_latency_ms: Optional[int] = None,
    ):
        self.log_event(
            event_type="user_final",
            user_text=user_text,
            user_turn_len_ms=user_turn_len_ms,
            asr_final_latency_ms=asr_final_latency_ms,
        )

    def log_barge_in_cut(self):
        self.log_event(
            event_type="barge_in_cut",
            interrupt_flag=True,
            barge_in_stop=1,
        )

    def log_barge_in_success(self):
        self.log_event(
            event_type="barge_in_success",
            barge_in_success_flag=1,
        )

    def log_false_cutin(self):
        self.log_event(
            event_type="false_cutin",
            false_cutin_flag=1,
        )

    def log_backchannel_overlap(self):
        self.log_event(
            event_type="backchannel_overlap",
            backchannel_overlap_flag=1,
        )

    def log_fallback(self, bot_text: str = ""):
        self.log_event(
            event_type="fallback",
            fallback_flag=1,
            bot_text=bot_text,
        )

    def log_llm_ready(self, llm_latency_ms: Optional[int]):
        self.log_event(
            event_type="llm_ready",
            llm_latency_ms=llm_latency_ms,
        )

    def close(self):
        if not self.file.closed:
            self.file.close()
