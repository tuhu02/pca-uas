import pandas as pd


def export_excel(path, sheets):
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        for name, frame in sheets.items():
            frame.to_excel(
                writer,
                sheet_name=name,
                index=False
            )