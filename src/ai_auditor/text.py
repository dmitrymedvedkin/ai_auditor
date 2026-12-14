from __future__ import annotations

import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation

import numpy as np

MONTHS = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4,
    "мая": 5, "июня": 6, "июля": 7, "августа": 8,
    "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}
MONTH_NAMES = {value: key for key, value in MONTHS.items()}
MONTHS.update({
    "январь": 1, "январе": 1, "февраль": 2, "феврале": 2,
    "март": 3, "марте": 3, "апрель": 4, "апреле": 4,
    "май": 5, "мае": 5, "июнь": 6, "июне": 6,
    "июль": 7, "июле": 7, "август": 8, "августе": 8,
    "сентябрь": 9, "сентябре": 9, "октябрь": 10, "октябре": 10,
    "ноябрь": 11, "ноябре": 11, "декабрь": 12, "декабре": 12,
})
STOPWORDS = {
    "и", "в", "на", "с", "по", "для", "от", "до", "за", "не", "или", "а",
    "the", "of", "and", "to", "исполнитель", "заказчик", "услуги", "услуга",
    "работы", "работа", "должен", "должна", "должны", "осуществляет", "предоставляет",
}


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).lower().replace("ё", "е")
    return re.sub(r"\s+", " ", value).strip()


def tokens(value: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-zA-Zа-яА-Я0-9]+", normalize_text(value))
        if len(token) > 2 and token not in STOPWORDS
    }


def lexical_similarity(left: str, right: str) -> float:
    a, b = tokens(left), tokens(right)
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    return intersection / max(1, len(a | b))


def parse_decimal(value: str | float | int | Decimal | None) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (float, int)):
        return Decimal(str(value))
    cleaned = unicodedata.normalize("NFKC", value)
    cleaned = cleaned.replace("−", "-").replace("–", "-").replace("—", "-")
    cleaned = re.sub(r"[^0-9,.-]", "", cleaned)
    if not cleaned or cleaned in {"-", ".", ","}:
        return None
    negative = cleaned.startswith("-")
    if negative:
        cleaned = cleaned[1:]
    if re.fullmatch(r"\d+(?:[ \u00a0]?\d+)*-\d{2}", value.strip()) or (
        "-" in cleaned and "," not in cleaned and "." not in cleaned
        and len(cleaned.rsplit("-", 1)[-1]) == 2
    ):
        cleaned = cleaned.replace("-", ".")
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        cleaned = cleaned.replace(",", ".")
    elif "." in cleaned:
        parts = cleaned.split(".")
        if len(parts) > 2:
            cleaned = "".join(parts[:-1]) + "." + parts[-1]
        elif len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) > 2:
            cleaned = "".join(parts)
    try:
        result = Decimal(cleaned)
        return -result if negative else result
    except InvalidOperation:
        return None


def parse_number(value: str | float | int | Decimal | None) -> float | None:
    result = parse_decimal(value)
    return float(result) if result is not None else None


def money(value: float | Decimal | None) -> str:
    if value is None:
        return "—"
    return f"{value:,.2f}".replace(",", " ").replace(".", ",")


def parse_dates(text: str) -> list[date]:
    found: list[date] = []
    for day, month, year in re.findall(r"\b(\d{1,2})[.](\d{1,2})[.](\d{4})\b", text):
        try:
            found.append(date(int(year), int(month), int(day)))
        except ValueError:
            pass
    pattern = r"\b(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})\b"
    for day, month, year in re.findall(pattern, text, flags=re.IGNORECASE):
        try:
            found.append(date(int(year), MONTHS[month.lower()], int(day)))
        except ValueError:
            pass
    return list(dict.fromkeys(found))


def date_ranges(text: str) -> list[tuple[date, date]]:
    dates = parse_dates(text)
    ranges: list[tuple[date, date]] = []
    normalized = normalize_text(text)
    for match in re.finditer(r"(?:с|с\s+даты\s+)?\s*(\d{1,2}[.]\d{1,2}[.]\d{4})\s*(?:по|–|-|—)\s*(\d{1,2}[.]\d{1,2}[.]\d{4})", normalized):
        pair = parse_dates(match.group(0))
        if len(pair) == 2:
            ranges.append((pair[0], pair[1]))
    if not ranges and len(dates) >= 2:
        ranges.append((dates[0], dates[1]))
    return ranges


def pil_to_numpy(image) -> np.ndarray:
    return np.asarray(image)
