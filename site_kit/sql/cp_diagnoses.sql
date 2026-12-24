-- CP children and their ICD diagnosis codes, from an OMOP CDM (PEDSnet) database, in Trino SQL.
-- extract_trino.py fills in the {placeholders}:
--
--   {codes_sql}   one row per diagnosis: person_id, code, vocabulary (defined in common.py)
--   {cohort_sql}  how CP children are chosen (defined in common.py, or COHORT_TABLE in site.env)
--   {schema}      catalog.schema holding the OMOP tables
--   {min_visits}  minimum number of visits per child (3 in the training cohort)
--
-- person_id is returned as text so that no tool rounds or reformats long identifiers.

WITH codes AS (
    {codes_sql}
),
cp AS (
    {cohort_sql}
),
eligible AS (
    SELECT v.person_id
    FROM   {schema}.visit_occurrence v
    JOIN   cp ON cp.person_id = v.person_id
    GROUP  BY v.person_id
    HAVING COUNT(DISTINCT v.visit_occurrence_id) >= {min_visits}
)
SELECT DISTINCT CAST(codes.person_id AS varchar) AS person_id, codes.code, codes.vocabulary
FROM   codes
JOIN   eligible ON eligible.person_id = codes.person_id
WHERE  codes.code IS NOT NULL AND codes.code <> ''
