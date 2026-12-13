"""场景任务的三个重建后端。"""


class PosterVioQualityError(ValueError):
    """poster_vio 输入有效，但观测或求解质量不足以交付轨迹。"""

    category = 'poster_vio_quality'

    def __init__(
        self,
        message: str,
        *,
        rejection_quality: dict | None = None,
        attempt_failures: list[dict] | None = None,
    ):
        super().__init__(message)
        self.rejection_quality = rejection_quality
        self.attempt_failures = list(attempt_failures) if attempt_failures is not None else []


class PosterIndependentQualityError(ValueError):
    """独立海报重建未通过可回退的质量门槛。"""

    category = 'poster_independent_quality'
