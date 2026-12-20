# Example outputs

Unedited output of `python src/main.py --test-queries` on December 17, 2026. Answers vary slightly between runs, and web results change over time. If the main Gemini model was busy, the output says that the backup model took over.

```text
Loading the 10-K (the first run also builds the search index)...

> What are Apple's top 3 risk factors mentioned in their latest 10-K, and what percentage of total revenue did they spend on R&D?
[Agent processing...]
WARNING: gemini-3.8-flash is unavailable (Gemini's rate limit or daily quota is used up. Wait and try again.) Switching to gemini-3.5-flash-lite.
To answer this, I will:
1. List the headings of the risk factors section in Apple's latest 10-K using document_outline to find the top risk factors
2. Search Apple's latest 10-K using document_qa for R&D expense and total net sales
3. Calculate the percentage of total revenue spent on R&D using calculate
[Tool: Document QA - Listing the headings of Item 1A]
[Tool: Document QA - Searching Item 7 for "Research and development expense and total net sales for fiscal year 2026"]
[Tool: Calculator - 45765 / 478834 * 100]
WARNING: Gemini returned 503; retrying in 2 s

- The top 3 risk factors listed in Apple's latest 10-K (Item 1A) are:
  - The Company's operations and performance depend significantly on global and regional economic conditions [10-K, Item 1A, Macroeconomic and Industry Risks, p. 6].
  - The Company's business can be impacted by political events, trade and other international disputes, geopolitical tensions, conflict, terrorism, natural disasters, public health issues, industrial accidents and other business interruptions [10-K, Item 1A, Macroeconomic and Industry Risks, p. 6].
  - Global markets for the Company's products and services are highly competitive and subject to rapid technological change, and the Company may be unable to compete effectively in these markets [10-K, Item 1A, Macroeconomic and Industry Risks, p. 7].

- For the fiscal year ended September 26, 2026, Apple spent $45,765 million on research and development out of total net sales of $478,834 million [10-K, Item 7, Operating Expenses, p. 27; 10-K, Item 7, Segment Operating Performance, p. 25], which equals 9.56% of total revenue [10-K, Item 7, Operating Expenses, p. 27; 10-K, Item 7, Segment Operating Performance, p. 25].

Sources:
- 10-K, Item 1A, Macroeconomic and Industry Risks, p. 6
  https://www.sec.gov/Archives/edgar/data/0000320193/000032019326000026/aapl-20260926.htm#ie59c230427654e04baa2d272b23a8a12_55
- 10-K, Item 1A, Macroeconomic and Industry Risks, p. 7
  https://www.sec.gov/Archives/edgar/data/0000320193/000032019326000026/aapl-20260926.htm#ie59c230427654e04baa2d272b23a8a12_55
- 10-K, Item 7, Operating Expenses, p. 27
  https://www.sec.gov/Archives/edgar/data/0000320193/000032019326000026/aapl-20260926.htm#ie59c230427654e04baa2d272b23a8a12_154
- 10-K, Item 7, Segment Operating Performance, p. 25
  https://www.sec.gov/Archives/edgar/data/0000320193/000032019326000026/aapl-20260926.htm#ie59c230427654e04baa2d272b23a8a12_109


> How does Apple's gross margin compare to Microsoft's current gross margin, and what reasons does Apple cite in their 10-K for any margin pressure?
[Agent processing...]
To answer this, I will:
1. Search the 10-K using document_outline for the risk factors section to find the top risk factors
2. Search the 10-K using document_qa for gross margin and margin pressure reasons
3. Search the live web using tavily_search for Microsoft's current gross margin
4. Calculate Apple's gross margin percentage using calculate
[Tool: Document QA - Searching Item 7 for "gross margin percentage and reasons for gross margin pressure or fluctuations"]
[Tool: Tavily Search - Searching the web for "Microsoft gross margin latest quarter FY 2026 2027"]

- Apple's total gross margin percentage for the fiscal year ended September 26, 2026, was 48.8% (total gross margin of $233,602 million on total net sales of $478,834 million) [10-K, Item 7, Gross Margin, p. 27].
- Microsoft's current gross margin for its first quarter of fiscal 2027 (the quarter ended September 30, 2026) was 67.8% [Web: earningsstory.com].
- In its 10-K, Apple cites the following reasons and factors for volatility and downward pressure on its gross margins:
  - Industry-wide supply constraints and rising costs for key components, including advanced semiconductors, memory, and storage [10-K, Item 1A, Financial Risks, p. 18].
  - Product pricing pressures and pricing actions taken by the company in response [10-K, Item 1A, Financial Risks, p. 18].
  - Increased competition and the company's ability to effectively stimulate demand for certain products and services [10-K, Item 1A, Financial Risks, p. 18].
  - Compressed product life cycles and supply shortages [10-K, Item 1A, Financial Risks, p. 18].
  - Potential increases in the cost of outside manufacturing services and costs related to developing, acquiring, and delivering content for services [10-K, Item 1A, Financial Risks, p. 18].
  - Managing product quality and warranty costs effectively [10-K, Item 1A, Financial Risks, p. 18].
  - Shifts in the mix of products and services, or in geographic, currency, or channel mix, including regulatory changes requiring product and service modifications [10-K, Item 1A, Financial Risks, p. 18].
  - Investments in new business strategies, such as artificial intelligence technologies [10-K, Item 1A, Financial Risks, p. 18].
  - Seasonality [10-K, Item 1A, Financial Risks, p. 18].
  - Changes to licensing arrangements resulting from legal proceedings, adverse regulatory developments, or commercial changes [10-K, Item 1A, Financial Risks, p. 18].
  - Foreign exchange rate fluctuations [10-K, Item 1A, Financial Risks, p. 18].
  - Inflation and other macroeconomic pressures [10-K, Item 1A, Financial Risks, p. 18].
  - The imposition of new or increased tariffs, trade restrictions, and retaliatory actions [10-K, Item 1A, Financial Risks, p. 18].
  - The introduction of new products or services with lower profit margins [10-K, Item 1A, Financial Risks, p. 18].

Sources:
- 10-K, Item 7, Gross Margin, p. 27
  https://www.sec.gov/Archives/edgar/data/0000320193/000032019326000026/aapl-20260926.htm#ie59c230427654e04baa2d272b23a8a12_145
- Web: earningsstory.com
  https://earningsstory.com/stocks/msft/gross-margin
- 10-K, Item 1A, Financial Risks, p. 18
  https://www.sec.gov/Archives/edgar/data/0000320193/000032019326000026/aapl-20260926.htm#ie59c230427654e04baa2d272b23a8a12_64
```
