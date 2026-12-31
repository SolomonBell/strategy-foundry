using System.Text.Json;
using QuantConnect;
using QuantConnect.Indicators;
using QuantConnect.Securities;
using QuantConnect.Securities.Equity;

// Replay the fixed rule independently. The input contains prices, never target weights.
var input = JsonSerializer.Deserialize<Inputs>(Console.In.ReadToEnd())!;
var clock = new TimeKeeper(input.Dates[0], TimeZones.NewYork);
var manager = new SecurityManager(clock);
var portfolio = new SecurityPortfolioManager(manager, null, null);
var cash = portfolio.CashBook["USD"];
cash.SetAmount(100000m);
var assets = input.Names.Select(name => {
    var symbol = new Symbol(SecurityIdentifier.GenerateEquity(name, Market.USA, false), name);
    var asset = new Equity(symbol, SecurityExchangeHours.AlwaysOpen(TimeZones.NewYork),
        cash, SymbolProperties.GetDefault("USD"), portfolio.CashBook, null, new SecurityCache());
    manager.Add(asset);
    return asset;
}).ToArray();
var signals = assets.Select(_ => new MomentumPercent(input.Lookback)).ToArray();
var values = new List<decimal>();
var first = input.Lookback + 1;
for (int i = 0; i < input.Dates.Length; i++) {
    clock.SetUtcDateTime(input.Dates[i]);
    var prices = input.Prices[i];
    for (int j = 0; j < assets.Length; j++)
        assets[j].Holdings.UpdateMarketPrice(prices[j]);
    portfolio.InvalidateTotalPortfolioValue();
    bool exit = i == input.Dates.Length - 1;
    if (i >= first && (exit || (i - first) % input.Interval == 0)) {
        var gross = portfolio.TotalPortfolioValue;
        var weights = new decimal[assets.Length];
        if (!exit) {
            var direction = input.Style == "momentum" ? 1 : -1;
            foreach (var j in Enumerable.Range(0, assets.Length)
                .Where(j => signals[j].Current.Value * direction > 0)
                .OrderByDescending(j => signals[j].Current.Value * direction)
                .Take(input.Count))
                weights[j] = 1m / input.Count;
        }
        var traded = assets.Select((asset,j) =>
            Math.Abs(asset.Holdings.HoldingsValue - weights[j] * gross)).Sum();
        var net = gross - traded * input.Cost / 10000m;
        for (int j = 0; j < assets.Length; j++)
            assets[j].Holdings.SetHoldings(prices[j], net * weights[j] / prices[j]);
        cash.SetAmount(net * (1m - weights.Sum()));
        portfolio.InvalidateTotalPortfolioValue();
    }
    if (i >= first) values.Add(portfolio.TotalPortfolioValue / 100000m);
    for (int j = 0; j < assets.Length; j++)
        signals[j].Update(input.Dates[i], prices[j]);
}
Console.WriteLine("EQUITY="+JsonSerializer.Serialize(values));
record Inputs(string[] Names, DateTime[] Dates, decimal[][] Prices, int Lookback,
              int Count, int Interval, string Style, decimal Cost);
