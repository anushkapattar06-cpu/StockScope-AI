"""Company catalog, featured tickers, and symbol resolution utilities."""

from dataclasses import dataclass

from data_collection import normalize_ticker


@dataclass(frozen=True)
class CompanyProfile:
    """Metadata for a searchable company or stock symbol."""

    symbol: str
    name: str
    sector: str
    exchange: str
    currency: str
    featured: bool = False
    aliases: tuple[str, ...] = ()


FEATURED_COMPANIES: tuple[CompanyProfile, ...] = (
    CompanyProfile(
        symbol="RELIANCE.NS",
        name="Reliance Industries",
        sector="Energy · Retail · Telecom",
        exchange="NSE",
        currency="₹",
        featured=True,
        aliases=("reliance", "reliance industries", "ril", "reliance.ns"),
    ),
    CompanyProfile(
        symbol="TCS.NS",
        name="Tata Consultancy Services",
        sector="Information Technology",
        exchange="NSE",
        currency="₹",
        featured=True,
        aliases=("tcs", "tata consultancy", "tata consultancy services", "tcs.ns"),
    ),
    CompanyProfile(
        symbol="INFY.NS",
        name="Infosys",
        sector="Information Technology",
        exchange="NSE",
        currency="₹",
        featured=True,
        aliases=("infy", "infosys", "infosys limited", "infy.ns"),
    ),
    CompanyProfile(
        symbol="BAJFINANCE.NS",
        name="Bajaj Finance",
        sector="Financial Services · NBFC",
        exchange="NSE",
        currency="₹",
        featured=True,
        aliases=("bajaj", "bajaj finance", "bajfinance", "bajfinance.ns"),
    ),
)

ADDITIONAL_COMPANIES: tuple[CompanyProfile, ...] = (
    CompanyProfile(
        symbol="HONASA.NS",
        name="Honasa Consumer (Mamaearth)",
        sector="Consumer · Personal Care",
        exchange="NSE",
        currency="₹",
        aliases=("mamaearth", "honasa", "honasa consumer", "honasa.ns"),
    ),
    CompanyProfile(
        symbol="HDFCBANK.NS",
        name="HDFC Bank",
        sector="Banking & Financial Services",
        exchange="NSE",
        currency="₹",
        aliases=("hdfc", "hdfc bank", "hdfcbank", "hdfcbank.ns"),
    ),
    CompanyProfile(
        symbol="ICICIBANK.NS",
        name="ICICI Bank",
        sector="Banking & Financial Services",
        exchange="NSE",
        currency="₹",
        aliases=("icici", "icici bank", "icicibank", "icicibank.ns"),
    ),
    CompanyProfile(
        symbol="SBIN.NS",
        name="State Bank of India",
        sector="Public Sector Banking",
        exchange="NSE",
        currency="₹",
        aliases=("sbi", "state bank", "state bank of india", "sbin", "sbin.ns"),
    ),
    CompanyProfile(
        symbol="BHARTIARTL.NS",
        name="Bharti Airtel",
        sector="Telecommunications",
        exchange="NSE",
        currency="₹",
        aliases=("airtel", "bharti airtel", "bhartiartl", "bhartiartl.ns"),
    ),
    CompanyProfile(
        symbol="ITC.NS",
        name="ITC Limited",
        sector="FMCG · Consumer Staples",
        exchange="NSE",
        currency="₹",
        aliases=("itc", "itc limited", "itc.ns"),
    ),
    CompanyProfile(
        symbol="HINDUNILVR.NS",
        name="Hindustan Unilever",
        sector="FMCG · Consumer Staples",
        exchange="NSE",
        currency="₹",
        aliases=("hul", "hindustan unilever", "hindunilvr", "hindunilvr.ns"),
    ),
    CompanyProfile(
        symbol="LT.NS",
        name="Larsen & Toubro",
        sector="Engineering & Infrastructure",
        exchange="NSE",
        currency="₹",
        aliases=("lt", "l&t", "larsen", "larsen & toubro", "lt.ns"),
    ),
    CompanyProfile(
        symbol="WIPRO.NS",
        name="Wipro",
        sector="Information Technology",
        exchange="NSE",
        currency="₹",
        aliases=("wipro", "wipro limited", "wipro.ns"),
    ),
    CompanyProfile(
        symbol="MARUTI.NS",
        name="Maruti Suzuki India",
        sector="Automobiles",
        exchange="NSE",
        currency="₹",
        aliases=("maruti", "maruti suzuki", "maruti.ns"),
    ),
    CompanyProfile(
        symbol="AAPL",
        name="Apple Inc.",
        sector="Consumer Technology",
        exchange="NASDAQ",
        currency="$",
        aliases=("apple", "aapl"),
    ),
    CompanyProfile(
        symbol="MSFT",
        name="Microsoft Corporation",
        sector="Cloud & Enterprise Software",
        exchange="NASDAQ",
        currency="$",
        aliases=("microsoft", "msft"),
    ),
    CompanyProfile(
        symbol="NVDA",
        name="NVIDIA Corporation",
        sector="Semiconductors & AI",
        exchange="NASDAQ",
        currency="$",
        aliases=("nvidia", "nvda"),
    ),
    CompanyProfile(
        symbol="GOOGL",
        name="Alphabet Inc.",
        sector="Internet & Cloud",
        exchange="NASDAQ",
        currency="$",
        aliases=("google", "alphabet", "googl"),
    ),
)

COMPANY_CATALOG: tuple[CompanyProfile, ...] = FEATURED_COMPANIES + ADDITIONAL_COMPANIES
_BY_SYMBOL: dict[str, CompanyProfile] = {c.symbol.upper(): c for c in COMPANY_CATALOG}


def currency_for_symbol(symbol: str) -> str:
    """Return display currency symbol inferred from exchange suffix."""
    profile = _BY_SYMBOL.get(symbol.strip().upper())
    if profile:
        return profile.currency
    return "₹" if symbol.strip().upper().endswith((".NS", ".BO")) else "$"


def get_company_profile(symbol: str) -> CompanyProfile:
    """Return known metadata for a ticker, or construct a fallback profile."""
    normalized = normalize_ticker(symbol)
    if normalized in _BY_SYMBOL:
        return _BY_SYMBOL[normalized]
    exchange = "NSE" if normalized.endswith(".NS") else "BSE" if normalized.endswith(".BO") else "Global"
    return CompanyProfile(
        symbol=normalized,
        name=normalized.removesuffix(".NS").removesuffix(".BO"),
        sector="Public Equity",
        exchange=exchange,
        currency=currency_for_symbol(normalized),
        featured=False,
    )


def search_suggestions(query: str, limit: int = 8) -> list[CompanyProfile]:
    """Return matching companies ordered by relevance for search suggestions."""
    cleaned = query.strip().lower()
    if not cleaned:
        return list(FEATURED_COMPANIES[:limit])

    scored: list[tuple[int, CompanyProfile]] = []
    for company in COMPANY_CATALOG:
        symbol_lower = company.symbol.lower()
        name_lower = company.name.lower()
        sector_lower = company.sector.lower()
        aliases_lower = tuple(alias.lower() for alias in company.aliases)

        if symbol_lower == cleaned or cleaned in aliases_lower:
            score = 0
        elif symbol_lower.startswith(cleaned) or name_lower.startswith(cleaned):
            score = 1
        elif any(alias.startswith(cleaned) for alias in aliases_lower):
            score = 2
        elif cleaned in symbol_lower or cleaned in name_lower or cleaned in sector_lower:
            score = 3
        else:
            continue
        scored.append((score, company))

    scored.sort(key=lambda item: (item[0], not item[1].featured, item[1].name))
    return [item[1] for item in scored[:limit]]


def resolve_company_query(query: str) -> tuple[str, CompanyProfile]:
    """Resolve a user search string to a validated Yahoo Finance ticker and profile."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Enter a company name or stock ticker symbol.")

    lowered = cleaned.lower()
    for company in COMPANY_CATALOG:
        if (
            lowered == company.symbol.lower()
            or lowered == company.name.lower()
            or lowered in company.aliases
        ):
            return company.symbol, company

    # Partial name match when unambiguous (single match in catalog).
    partial_matches = search_suggestions(cleaned, limit=5)
    if len(partial_matches) == 1 and " " in cleaned:
        return partial_matches[0].symbol, partial_matches[0]

    # Fall back to direct Yahoo Finance ticker validation.
    symbol = normalize_ticker(cleaned)
    return symbol, get_company_profile(symbol)
