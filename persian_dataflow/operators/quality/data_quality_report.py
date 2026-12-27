
from copy import deepcopy


class DataQualityReport:
    """
    Aggregate reports produced by Data Quality operators.

    This class does not execute operators or modify input data.
    It only combines their reports into a unified structure.
    """

    def __init__(
        self,
        missing_report=None,
        validation_report=None,
        duplicate_report=None,
        anomaly_report=None,
    ):
        self.missing_report = self._validate_report(
            missing_report, "missing_report"
        )
        self.validation_report = self._validate_report(
            validation_report, "validation_report"
        )
        self.duplicate_report = self._validate_report(
            duplicate_report, "duplicate_report"
        )
        self.anomaly_report = self._validate_report(
            anomaly_report, "anomaly_report"
        )

        self.last_report = {}

    @staticmethod
    def _validate_report(report, report_name):
        if report is None:
            return {}

        if not isinstance(report, dict):
            raise TypeError(
                f"{report_name} must be a dictionary or None."
            )

        return deepcopy(report)

    @staticmethod
    def _get_total_rows(reports):
        totals = [
            report["total_rows"]
            for report in reports
            if "total_rows" in report
        ]

        if not totals:
            return None

        if len(set(totals)) != 1:
            raise ValueError(
                "Data Quality reports have inconsistent total_rows."
            )

        return totals[0]

    def generate(self, total_columns=None):
        reports = [
            self.missing_report,
            self.validation_report,
            self.duplicate_report,
            self.anomaly_report,
        ]

        total_rows = self._get_total_rows(reports)

        if total_columns is not None:
            if (
                isinstance(total_columns, bool)
                or not isinstance(total_columns, int)
                or total_columns < 0
            ):
                raise ValueError(
                    "total_columns must be a non-negative integer."
                )

        report = {
            "dataset": {
                "total_rows": total_rows,
                "total_columns": total_columns,
            },
            "missing_values": {
                "total_missing_values": sum(
                    column.get("missing_count", 0)
                    for column in self.missing_report.get(
                        "columns", {}
                    ).values()
                ),
                "rows_with_missing_values": (
                    self.missing_report.get(
                        "rows_with_missing_values"
                    )
                ),
                "columns": deepcopy(
                    self.missing_report.get("columns", {})
                ),
            },
            "validation": {
                "valid_rows": self.validation_report.get(
                    "valid_rows"
                ),
                "invalid_rows": self.validation_report.get(
                    "invalid_rows"
                ),
                "valid_percentage": self.validation_report.get(
                    "valid_percentage"
                ),
                "errors_by_rule": deepcopy(
                    self.validation_report.get(
                        "errors_by_rule", {}
                    )
                ),
            },
            "duplicates": {
                "duplicate_rows": self.duplicate_report.get(
                    "duplicate_rows"
                ),
                "unique_rows": self.duplicate_report.get(
                    "unique_rows"
                ),
                "duplicate_percentage": (
                    self.duplicate_report.get(
                        "duplicate_percentage"
                    )
                ),
                "removed_rows": self.duplicate_report.get(
                    "removed_rows"
                ),
                "checked_columns": deepcopy(
                    self.duplicate_report.get(
                        "checked_columns", []
                    )
                ),
            },
            "anomalies": {
                "anomaly_rows": self.anomaly_report.get(
                    "anomaly_rows"
                ),
                "normal_rows": self.anomaly_report.get(
                    "normal_rows"
                ),
                "anomaly_percentage": (
                    self.anomaly_report.get(
                        "anomaly_percentage"
                    )
                ),
                "checked_columns": deepcopy(
                    self.anomaly_report.get(
                        "checked_columns", []
                    )
                ),
                "columns": deepcopy(
                    self.anomaly_report.get("columns", {})
                ),
            },
            "available_reports": {
                "missing_values": bool(self.missing_report),
                "validation": bool(self.validation_report),
                "duplicates": bool(self.duplicate_report),
                "anomalies": bool(self.anomaly_report),
            },
        }

        self.last_report = report

        return deepcopy(report)
