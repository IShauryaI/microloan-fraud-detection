"""Load the PPP loan files and build one row of features per loan.

Everything here is known on the day of the application. Three kinds of columns are left
out on purpose:

* Loan term and forgiveness fields. They were changed after a loan went unpaid, so they
  give away the answer.
* Race, ethnicity, gender and veteran status. They must not affect a decision about a loan.
* Counts that include later loans. Each count only looks at the same day or earlier.
"""

from pathlib import Path

import duckdb

LOW, HIGH = 10_000, 20_000

LOAD = """
create or replace table loans as
select
    LoanNumber as loan_id,
    strptime(DateApproved, '%m/%d/%Y')::date as approved,
    LoanStatus as status,
    try_cast(InitialApprovalAmount as double) as amount,
    coalesce(try_cast(JobsReported as double), 0) as jobs,
    ProcessingMethod as method,
    BorrowerState as state,
    left(BorrowerZip, 5) as zip,
    lower(trim(coalesce(BorrowerAddress, ''))) as address,
    lower(trim(coalesce(BorrowerName, ''))) as name,
    OriginatingLender as lender,
    SBAOfficeCode as office,
    left(NAICSCode, 4) as industry,
    BusinessType as business_type,
    BusinessAgeDescription as business_age,
    RuralUrbanIndicator as rural,
    HubzoneIndicator as hubzone,
    LMIIndicator as low_income_area,
    FranchiseName is not null as franchise,
    try_cast(PAYROLL_PROCEED as double) as payroll
from read_csv(?, all_varchar = true, header = true, union_by_name = true, encoding = 'latin-1', ignore_errors = true)
where try_cast(InitialApprovalAmount as double) > 0
"""

BUILD = r"""
create or replace table features as
select
    loan_id, approved, status, amount, jobs, method, state, lender, office, industry,
    business_type, business_age, rural, hubzone, low_income_area,
    franchise::int as franchise,
    amount / greatest(jobs, 1) as amount_per_job,
    (amount % 1000 = 0)::int as round_amount,
    (amount = 20000)::int as exactly_20000,
    coalesce(payroll / amount, -1) as payroll_share,
    length(name) as name_length,
    regexp_matches(name, '\b(llc|inc|corp|co|ltd|pllc|pc)\b')::int as company_name,
    regexp_matches(name, '[0-9]')::int as digit_in_name,
    regexp_matches(address, '(\b(apt|unit|po box|lot|trlr)\b|#)')::int as home_address,
    (address in ('', 'n/a'))::int as no_address,
    count(*) over (partition by address, zip order by approved) as same_address,
    count(*) over (partition by name order by approved) as same_name,
    count(*) over (partition by zip, approved) as zip_same_day,
    count(*) over (partition by zip order by approved) as zip_so_far,
    count(*) over (partition by lender, approved) as lender_same_day,
    count(*) over (partition by lender, approved, zip, amount) as identical_same_day
from loans
"""

TEXT_COLUMNS = [
    "method", "state", "lender", "office", "industry", "business_type",
    "business_age", "rural", "hubzone", "low_income_area",
]  # fmt: skip


def build(source: str, output: Path) -> dict:
    """Read every CSV that matches `source`, and save the small loans to a Parquet file."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        db.execute(LOAD, [source])
        db.execute(BUILD)
        total, first, last = db.execute("select count(*), min(approved), max(approved) from loans").fetchone()
        small = f"from features where amount between {LOW} and {HIGH}"
        counts = dict(db.execute(f"select status, count(*) {small} group by 1").fetchall())
        db.execute(f"copy (select * {small}) to '{output}' (format parquet)")
    return {
        "loans_read": total,
        "first_day": str(first),
        "last_day": str(last),
        "loans_in_range": sum(counts.values()),
        "status_in_range": counts,
    }
