# Power BI

Open the app -> **Reports & Exports** -> *Power BI pack*. It writes star-schema CSVs, `measures.dax` and a README into `exports/powerbi/`.
In Power BI Desktop: Get Data -> Folder/Text-CSV, load all files, create relationships on the `_id` columns shown in the README, then paste the DAX measures.
