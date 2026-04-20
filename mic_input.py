from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import sounddevice as sd
from faster_whisper import WhisperModel
from scipy.io.wavfile import write


@dataclass(slots=True)
class WhisperRecorderConfig:
    samplerate: int = 16000
    duration: int = 5
    channels: int = 1
    audio_dtype: str = "float32"
    model_name: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    local_files_only: bool = True
    audio_path: Path = field(default_factory=lambda: Path("input.wav"))
    jsonl_path: Path = field(
        default_factory=lambda: Path("transcripts") / "audio_transcriptions.jsonl"
    )


class MicWhisperRecorder:
    def __init__(self, config: WhisperRecorderConfig | None = None) -> None:
        self.config = config or WhisperRecorderConfig()
        self._model: WhisperModel | None = None

    def record_audio(self) -> datetime:
        print("🎤 Recording...")
        recording_started_at = datetime.now(timezone.utc)
        audio = sd.rec(
            int(self.config.duration * self.config.samplerate),
            samplerate=self.config.samplerate,
            channels=self.config.channels,
            dtype=self.config.audio_dtype,
        )
        sd.wait()

        self.config.audio_path.parent.mkdir(parents=True, exist_ok=True)
        write(self.config.audio_path, self.config.samplerate, audio)
        return recording_started_at

    def load_model(self) -> WhisperModel:
        if self._model is None:
            print(
                f"🧠 Loading {self.config.model_name} model on {self.config.device.upper()}..."
            )
            self._model = WhisperModel(
                self.config.model_name,
                device=self.config.device,
                compute_type=self.config.compute_type,
                local_files_only=self.config.local_files_only,
            )

        return self._model

    def transcribe_file(self, audio_path: Path | None = None) -> tuple[list[Any], Any]:
        target_audio_path = Path(audio_path or self.config.audio_path)
        model = self.load_model()

        print("📝 Transcribing...")
        segments, info = model.transcribe(str(target_audio_path))
        return list(segments), info

    @staticmethod
    def build_full_text(segments: list[Any]) -> str:
        return " ".join(
            segment.text.strip() for segment in segments if segment.text.strip()
        )

    @staticmethod
    def build_segment_payload(
        index: int,
        segment: Any,
        recording_started_at: datetime,
    ) -> dict[str, Any]:
        return {
            "segment_index": index,
            "start_seconds": segment.start,
            "end_seconds": segment.end,
            "start_utc": (
                recording_started_at + timedelta(seconds=segment.start)
            ).isoformat(),
            "end_utc": (
                recording_started_at + timedelta(seconds=segment.end)
            ).isoformat(),
            "text": segment.text.strip(),
            "avg_logprob": getattr(segment, "avg_logprob", None),
            "no_speech_prob": getattr(segment, "no_speech_prob", None),
        }

    def build_record(
        self,
        segments: list[Any],
        info: Any,
        recording_started_at: datetime,
        audio_path: Path | None = None,
    ) -> dict[str, Any]:
        target_audio_path = Path(audio_path or self.config.audio_path)
        full_text = self.build_full_text(segments)

        return {
            "schema_version": "1.0.0",
            "record_type": "audio_transcription",
            "session_id": str(uuid.uuid4()),
            "created_at_utc": recording_started_at.isoformat(),
            "source": Path(__file__).name,
            "audio": {
                "file_path": str(target_audio_path.resolve()),
                "sample_rate_hz": self.config.samplerate,
                "channels": self.config.channels,
                "dtype": self.config.audio_dtype,
                "duration_seconds": self.config.duration,
            },
            "transcription": {
                "model_name": self.config.model_name,
                "device": self.config.device,
                "compute_type": self.config.compute_type,
                "language": getattr(info, "language", None),
                "language_probability": getattr(info, "language_probability", None),
                "full_text": full_text,
                "segment_count": len(segments),
                "segments": [
                    self.build_segment_payload(index, segment, recording_started_at)
                    for index, segment in enumerate(segments)
                ],
            },
            "agent_metadata": {
                "input_format": "jsonl",
                "consumer": "downstream-agent",
                "status": "ready",
            },
        }

    def append_record(self, record: dict[str, Any]) -> None:
        self.config.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self.config.jsonl_path.open("a", encoding="utf-8") as jsonl_file:
            jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def print_summary(self, record: dict[str, Any]) -> None:
        full_text = record["transcription"]["full_text"]
        print("✅ Full transcription:")
        print(full_text if full_text else "[no speech detected]")
        print(f"💾 JSONL appended to {self.config.jsonl_path}")

    def process_audio_file(
        self,
        audio_path: Path | None = None,
        recording_started_at: datetime | None = None,
        *,
        append_record: bool = True,
    ) -> dict[str, Any]:
        target_audio_path = Path(audio_path or self.config.audio_path)
        started_at = recording_started_at or datetime.now(timezone.utc)
        segments, info = self.transcribe_file(target_audio_path)
        record = self.build_record(segments, info, started_at, target_audio_path)

        if append_record:
            self.append_record(record)
            self.print_summary(record)

        return record

    def run(self) -> dict[str, Any]:
        recording_started_at = self.record_audio()
        return self.process_audio_file(
            self.config.audio_path,
            recording_started_at,
            append_record=True,
        )


def parse_args() -> argparse.Namespace:
    default_config = WhisperRecorderConfig()
    parser = argparse.ArgumentParser(
        description=(
            "Record microphone audio, transcribe it with faster-whisper, "
            "and append a JSONL record."
        )
    )
    parser.add_argument(
        "--samplerate",
        type=int,
        default=default_config.samplerate,
        help=f"Sample rate in Hz (default: {default_config.samplerate}).",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=default_config.duration,
        help=f"Recording duration in seconds (default: {default_config.duration}).",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=default_config.channels,
        help=f"Number of audio channels (default: {default_config.channels}).",
    )
    parser.add_argument(
        "--audio-dtype",
        default=default_config.audio_dtype,
        help=(
            "NumPy dtype for the recording buffer "
            f"(default: {default_config.audio_dtype})."
        ),
    )
    parser.add_argument(
        "--model-name",
        default=default_config.model_name,
        help=f"Whisper model name to load (default: {default_config.model_name}).",
    )
    parser.add_argument(
        "--device",
        default=default_config.device,
        help=f"Inference device to use (default: {default_config.device}).",
    )
    parser.add_argument(
        "--compute-type",
        default=default_config.compute_type,
        help=f"faster-whisper compute type (default: {default_config.compute_type}).",
    )
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=default_config.local_files_only,
        help=(
            "Only use locally cached Whisper model files "
            f"(default: {default_config.local_files_only})."
        ),
    )
    parser.add_argument(
        "--audio-path",
        default=str(default_config.audio_path),
        help=(
            "Path to save the recorded WAV file "
            f"(default: {default_config.audio_path})."
        ),
    )
    parser.add_argument(
        "--jsonl-path",
        default=str(default_config.jsonl_path),
        help=(
            "Path to append JSONL transcript records "
            f"(default: {default_config.jsonl_path})."
        ),
    )
    return parser.parse_args()


def build_config_from_args(args: argparse.Namespace) -> WhisperRecorderConfig:
    return WhisperRecorderConfig(
        samplerate=args.samplerate,
        duration=args.duration,
        channels=args.channels,
        audio_dtype=args.audio_dtype,
        model_name=args.model_name,
        device=args.device,
        compute_type=args.compute_type,
        local_files_only=args.local_files_only,
        audio_path=Path(args.audio_path),
        jsonl_path=Path(args.jsonl_path),
    )


def main() -> None:
    args = parse_args()
    recorder = MicWhisperRecorder(build_config_from_args(args))
    recorder.run()


if __name__ == "__main__":
    main()