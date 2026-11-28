
from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, Index
from datetime import datetime, timezone
from app.database import Base


class Detection(Base):
    __tablename__ = "detections"

    __table_args__ = (
        Index(
            "ix_detections_camera_plate_timestamp",
            "camera_id",
            "plate_text",
            "timestamp",
        ),
    )

    id = Column(Integer, primary_key=True)
    event_id = Column(String, unique=True)
    camera_id = Column(String, nullable=False, index=True)
    plate_text = Column(String, nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    timestamp = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)
    alert_type = Column(String, nullable=False)
    message = Column(String, nullable=False)
    plate_text = Column(String, nullable=True)
    camera_id = Column(String, nullable=True)
    detection_event_id = Column(String, nullable=True)

    status = Column(
        String,
        nullable=False,
        default="active"
    )

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc)
    )

    acknowledged_at = Column(
        DateTime(timezone=True),
        nullable=True
    )

    resolved_at = Column(
        DateTime(timezone=True),
        nullable=True
    )


class Watchlist(Base):
    __tablename__ = "watchlist"

    id = Column(Integer, primary_key=True, index=True)
    plate_text = Column(String, nullable=False, unique=True, index=True)
    reason = Column(String, nullable=True)
    camera_id = Column(String, nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc)
    )
