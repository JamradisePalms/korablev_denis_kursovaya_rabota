import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path("source/autokz2019.csv")
RESULT = Path("autokz2019_clean.csv")

COLUMNS = {
    "Год": "year",
    "Месяц": "month",
    "Компания": "company",
    "Бренд": "brand",
    "Модель": "model",
    "Модификация": "version",
    "Год выпуска": "production_year",
    "Страна-производитель": "country_code",
    "Вид топлива": "fuel_type",
    "Объём двиг, л,": "engine_l",
    "Коробка передач": "transmission",
    "Тип привода": "drive_type",
    "Регион": "region",
    "Область": "area",
    "Наименование дилерского центра": "dealer",
    "Количество": "quantity",
    "Цена, USD": "unit_price_usd",
    "Продажа, USD": "total_usd",
    "Сегментация 2013": "segment_2013",
    "Класс 2013": "class_2013",
}
SALES_COLUMNS = ["quantity", "unit_price_usd", "total_usd"]
CATEGORIES = ["fuel_type", "transmission", "drive_type", "segment_2013", "class_2013"]

MONTH_NUMBERS = {
    "январь": 1,
    "февраль": 2,
    "март": 3,
    "апрель": 4,
    "май": 5,
    "июнь": 6,
    "июль": 7,
    "август": 8,
    "сентябрь": 9,
    "октябрь": 10,
    "ноябрь": 11,
    "декабрь": 12,
}
COMPANY_NAMES = {
    "Mercur Autos": "Mercur Auto",
    "Меркур Авто": "Mercur Auto",
    "Ravon Motors Kazakstan": "Равон Моторс Казахстан",
    "Автокапитал": "Autokapital",
    "ММС Рус": "MMC RUS",
    "Hino Motors": "Хино Моторс Казахстан",
    "Каспиан Моторс": "Caspian Motors",
}
COUNTRY_CODES = {
    "Австрия": "AUT",
    "Белоруссия": "BLR",
    "Бельгия": "BEL",
    "Венгрия": "HUN",
    "Германия": "DEU",
    "Испания": "ESP",
    "Китай": "CHN",
    "Корея": "KOR",
    "Нидерланды": "NLD",
    "Польша": "POL",
    "Республика Казахстан": "KAZ",
    "Российская Федерация": "RUS",
    "США": "USA",
    "Таиланд": "THA",
    "Турция": "TUR",
    "Узбекистан": "UZB",
    "Швеция": "SWE",
    "Япония": "JPN",
    "UK": "GBR",
}
FUEL_CODES = {
    "бензин": "F",
    "дизель": "D",
    "электро": "E",
    "электричество": "E",
    "гибрид": "HYB",
}
DRIVE_CODES = {
    "4wd": "4WD",
    "awd": "4WD",
    "4x4": "4WD",
    "полный": "4WD",
    "полныйпривод": "4WD",
    "quattro": "4WD",
    "4motion": "4WD",
    "передний": "FWD",
    "передний(ff)": "FWD",
    "ff": "FWD",
    "fwd": "FWD",
    "задний": "RWD",
    "rwd": "RWD",
    "2wd": "2WD",
    "4x2": "2WD",
    "4x2.2": "2WD",
}


def read_raw(path=SOURCE):
    return pd.read_csv(
        path, sep=";", decimal=",", encoding="utf-8-sig", low_memory=False
    )


def prepare_columns(raw):
    sales = raw.dropna(how="all").loc[:, list(COLUMNS)].rename(columns=COLUMNS)
    text_columns = sales.columns.difference(["year", *SALES_COLUMNS])

    for column in text_columns:
        text = sales[column].astype("string").str.strip()
        sales[column] = text.str.replace(r"\s+", " ", regex=True)

    for column in SALES_COLUMNS:
        if not pd.api.types.is_numeric_dtype(sales[column]):
            text = sales[column].astype("string").str.replace(r"\s+", "", regex=True)
            sales[column] = pd.to_numeric(text.str.replace(",", "."))

    return sales


def clean_transactions(sales):
    no_quantity = sales["quantity"].fillna(0) == 0
    no_activity = no_quantity & (sales["total_usd"] == 0)
    sales = sales.loc[~no_activity].copy()

    if sales[SALES_COLUMNS].isna().any().any():
        raise ValueError("У продажи не указано количество, цена или сумма")
    if (sales["unit_price_usd"] <= 0).any() or (sales["quantity"] == 0).any():
        raise ValueError("Цена должна быть положительной, а количество — ненулевым")

    if (sales["quantity"] % 1 != 0).any():
        raise ValueError("Количество машин должно быть целым")
    sales["quantity"] = sales["quantity"].astype("int64")
    expected = sales["unit_price_usd"] * sales["quantity"]
    if not np.allclose(expected, sales["total_usd"], rtol=0, atol=0.01):
        raise ValueError("Расхождение между суммой и ценой × количество превышает цент")
    return sales


def month_end(year, month):
    number = month.str.lower().map(MONTH_NUMBERS)
    if year.isna().any() or number.isna().any():
        raise ValueError("Проверьте год и месяц продажи")

    first_day = pd.to_datetime({"year": year, "month": number, "day": 1})
    return first_day + pd.offsets.MonthEnd(0)


def fix_renault_columns(sales):
    shifted = (
        (sales["brand"] == "Renault")
        & sales["fuel_type"].isin(["1,6", "2"])
        & sales["engine_l"].isin(["AT", "MT", "0"])
    )
    sales.loc[shifted, "transmission"] = sales.loc[shifted, "engine_l"]
    sales.loc[shifted, "engine_l"] = sales.loc[shifted, "fuel_type"]
    sales.loc[shifted, "fuel_type"] = pd.NA


def fuel_codes(sales):
    fuel = sales["fuel_type"].str.lower().map(FUEL_CODES)
    version = sales["version"].str.lower()
    hybrid = version.str.contains(r"\b(?:hybrid|hybr)\b")
    diesel = version.str.contains(r"\b(?:diesel|tdi)\b")
    jaguar_electric = (sales["brand"] == "Jaguar") & (sales["model"] == "I-Pace")

    fuel.loc[hybrid] = "HYB"
    fuel.loc[diesel & fuel.isna()] = "D"
    fuel.loc[jaguar_electric | (version == "iev7s")] = "E"
    return fuel


def engine_litres(sales):
    engine = sales["engine_l"].str.replace(",", ".")
    power_or_capacity = engine.str.contains(r"л\.с\.|kwh|квт", case=False, na=False)
    engine = engine.mask(power_or_capacity)
    litres = engine.str.extract(r"^(\d+(?:\.\d+)?)", expand=False).astype(float)

    version_pattern = r"\b([1-6]\.\d)(?=T? (?:MT|AT|CVT|TDI|Ti))"
    from_version = sales["version"].str.extract(version_pattern, expand=False)
    litres = litres.fillna(from_version.astype(float))

    niva = (sales["brand"] == "Chevrolet") & (sales["model"] == "Niva")
    april = sales["sale_date"].eq("2019-04-30")
    sequence = [n + 0.7 for n in range(2, 27)]
    anomaly = niva & april & litres.isin(sequence)
    typical = litres[niva & ~anomaly].mode()
    if len(typical) == 1:
        litres.loc[anomaly] = typical.iloc[0]

    electric = sales["fuel_type"].eq("E").fillna(False)
    return litres.mask(electric | (litres <= 0))


def transmission_from_version(version):
    version = version.str.upper()
    manual = version.str.contains(r"\b(?:[MМ][TТ]|МКПП?)\d*\b", na=False)
    automatic = version.str.contains(r"\b(?:CVT|[AА][TТ]|АКПП?)\d*\b", na=False)

    hint = pd.Series(pd.NA, index=version.index, dtype="string")
    hint.loc[manual & ~automatic] = "Механика"
    hint.loc[automatic & ~manual] = "Автомат"
    return hint


def gearbox(values, version):
    code = values.str.upper().str.replace(r"[\s/.-]", "", regex=True)
    without_gears = code.str.replace(r"^\d+", "", regex=True)
    latin_code = without_gears.str.translate(str.maketrans("АМТ", "AMT"))

    manual = latin_code.isin(["M", "MT"]) | code.isin(
        ["МЕХ", "МКП", "МКПП", "МЕХАНИКА"]
    )
    automatic = latin_code.isin(["A", "AT", "AMT"]) | code.str.contains(
        "CVT|DSG|DCT|PDK|TRONIC|POWERSHIFT|АКП|АВТОМАТ", na=False
    )

    transmission = pd.Series(pd.NA, index=values.index, dtype="string")
    transmission.loc[manual] = "Механика"
    transmission.loc[automatic] = "Автомат"
    return transmission.fillna(transmission_from_version(version))


def drive_type(values, version):
    code = values.str.lower().str.replace("х", "x").str.replace(" ", "")
    drive = code.map(DRIVE_CODES)

    missing = values.isna() | values.eq("")
    version = version.str.lower().str.replace("х", "x")
    full = version.str.contains(r"\b(?:4motion|4x4)\b", na=False)
    single = version.str.contains(r"\b4x2\b", na=False)
    drive.loc[missing & full & ~single] = "4WD"
    drive.loc[missing & single & ~full] = "2WD"
    return drive


def clean_specs(sales):
    fix_renault_columns(sales)
    sales["version"] = sales["version"].fillna("")
    sales["fuel_type"] = fuel_codes(sales)
    sales["engine_l"] = engine_litres(sales)
    sales["drive_type"] = drive_type(sales["drive_type"], sales["version"])
    sales["transmission"] = gearbox(sales["transmission"], sales["version"])


def clean_rows(raw):
    sales = prepare_columns(raw)
    sales = clean_transactions(sales)

    sale_date = month_end(sales["year"], sales["month"])
    sales.insert(0, "sale_date", sale_date)
    year = sales["production_year"].str.replace(" ", "")
    sales["production_year"] = pd.to_numeric(year).astype("Int64")

    sales["company"] = sales["company"].replace(COMPANY_NAMES)
    sales["is_mercur_outlet"] = sales["dealer"].str.match(
        r"^(?:Mercur Autos?|Меркур Авто)\b", case=False, na=False
    )
    sales["region"] = sales["region"].str.title()
    sales["area"] = sales["area"].str.replace(r"^г\.\s*", "Г. ", regex=True).str.title()
    sales["country_code"] = sales["country_code"].map(COUNTRY_CODES)
    if sales["country_code"].isna().any():
        raise ValueError("Проверьте справочник стран")

    clean_specs(sales)
    return sales.drop(columns=["year", "month", "dealer", "version"])


def aggregate(rows):
    dimensions = rows.columns.drop(["quantity", "total_usd"]).tolist()
    sales = rows.assign(is_return=rows["quantity"] < 0)
    groups = sales.groupby([*dimensions, "is_return"], dropna=False, observed=True)
    summary = groups.agg(
        quantity=("quantity", "sum"),
        total_usd=("total_usd", "sum"),
        source_rows=("quantity", "size"),
    )
    summary = summary.reset_index().drop(columns="is_return")
    summary[CATEGORIES] = summary[CATEGORIES].astype("category")

    if summary.duplicated().any() or summary["source_rows"].sum() != len(rows):
        raise ValueError("При объединении возникли повторы или потерялись строки")
    for column in ["quantity", "total_usd"]:
        before = rows[column].sum()
        after = summary[column].sum()
        if not np.isclose(before, after, rtol=0, atol=0.001):
            raise ValueError(f"Изменилась сумма в поле {column}")
    return summary


def save_csv(df, path=RESULT):
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.6f",
    )


def read_clean(path=RESULT):
    types = dict.fromkeys(CATEGORIES, "category")
    types.update(production_year="Int64", is_mercur_outlet="boolean", model="string")
    return pd.read_csv(
        path, parse_dates=["sale_date"], dtype=types, encoding="utf-8-sig"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Очистка продаж автомобилей в Казахстане"
    )
    parser.add_argument("input", type=Path, nargs="?", default=SOURCE)
    parser.add_argument("output", type=Path, nargs="?", default=RESULT)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Укажите другой путь для итогового файла")

    raw = read_raw(args.input)
    sales = clean_rows(raw)
    result = aggregate(sales)
    save_csv(result, args.output)
    total_cars = result["quantity"].sum()
    print(
        f"Строк было {len(raw)}, стало {len(result)}. Машин с экспортом {total_cars}."
    )


if __name__ == "__main__":
    main()
