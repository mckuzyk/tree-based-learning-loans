ORDINAL_CATEGORIES: dict[str, list[str]] = {
    "grade": list("ABCDEFG"),
    "sub_grade": [f"{g}{n}" for g in "ABCDEFG" for n in range(1, 6)],
}
