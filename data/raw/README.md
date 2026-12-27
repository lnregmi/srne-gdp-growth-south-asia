# Raw data (source files)

Files as downloaded, unmodified. The scripts read them from this folder.

| File | Source | Content |
|---|---|---|
| `API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2_10984.zip` | World Bank, World Development Indicators (WDI), December 2026 release | GDP growth (annual %), all economies, 1960–2025 |
| `API_NV.AGR.TOTL.KD.ZG_DS2_en_csv_v2_17312.zip` | WDI | Agriculture, forestry and fishing, value added (annual % growth) |
| `API_NY.GDP.DEFL.KD.ZG_DS2_en_csv_v2_11350.zip` | WDI | Inflation, GDP deflator (annual %) |
| `API_NE.IMP.GNFS.ZS_DS2_EN_csv_v2_141.zip` | WDI | Imports of goods and services (% of GDP) |
| `API_BX.TRF.PWKR.DT.GD.ZS_DS2_en_csv_v2_11345.zip` | WDI | Personal remittances, received (% of GDP) |
| `nigeria_adewale_indicators.csv` | WDI, retrieved through the World Bank API | Nigeria 2000–2021: GDP (constant 2015 US$), health expenditure, net migration, population, life expectancy, access to electricity, internet use — the six indicators of Adewale et al. (2024) |
| `nepal_indicators.csv` | WDI, retrieved through the World Bank API | Nepal 1960–2025: GDP growth and level, remittances, India growth, inflation, imports and the same six indicators |
| `Monetary-survey-DDD.xlsx` | Nepal Rastra Bank, Current Macroeconomic and Financial Situation, monetary survey (sheet `MA`) | Monthly M1, M2 and private-sector credit, fiscal years 1998– |
| `Tourist-arrivals-2.xlsx` | Nepal Rastra Bank | Monthly tourist arrivals |
| `Exchange-rate.xlsx` | Nepal Rastra Bank | Monthly NPR/USD middle rate |
| `NPL.json` | Climatic Research Unit, CRU TS 4.07, through the World Bank Climate Change Knowledge Portal | Monthly precipitation of Nepal [mm] to 2022 |

The monsoon rainfall of 2023–2025 (June–September) comes from CRU TS 4.10 on the
same portal; the twelve monthly values are written out in `code/01_build_panel.py`.

## Terms

World Bank data: Creative Commons Attribution 4.0 (CC BY 4.0). CRU TS: Open
Government Licence / CC BY 4.0 as stated by the Climatic Research Unit. Nepal
Rastra Bank publishes its statistics for public use; check its terms before
redistribution in a public repository.
