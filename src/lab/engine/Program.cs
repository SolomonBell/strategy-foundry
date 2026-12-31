using QuantConnect;
using QuantConnect.Algorithm;
using QuantConnect.Data;
using QuantConnect.Lean.Engine;
using QuantConnect.Orders;
using QuantConnect.Orders.Fees;
using QuantConnect.Util;
using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Initializer.Start();
using var system = Initializer.GetSystemHandlers();
var job = system.JobQueue.NextJob(out var path);
using var handlers = Initializer.GetAlgorithmHandlers();
var manager = new AlgorithmManager(false, job);
system.LeanManager.Initialize(system, handlers, job, manager);
OS.Initialize();
new Engine(system, handlers, false).Run(job, manager, path, WorkerThread.Instance);
File.WriteAllText("state.txt", manager.State.ToString());
return manager.State == AlgorithmStatus.Completed ? 0 : 1;

public class FoundryReplay : QCAlgorithm
{
    readonly List<Symbol> assets = new();
    readonly List<decimal[]> closes = new();
    readonly string[] dates = File.ReadAllLines("sessions.txt");
    readonly bool reverse = File.ReadAllText("style.txt").Trim() == "reversal";
    public override void Initialize()
    {
        SetStartDate(DateTime.Parse(dates.First()));
        SetEndDate(DateTime.Parse(dates.Last()));
        SetCash(1000000);
        Settings.DailyPreciseEndTime = true;
        foreach (var ticker in new[] {"QQQ","TLT","GLD","IWM"})
        {
            var security = AddEquity(ticker, Resolution.Daily, fillForward: false,
                dataNormalizationMode: DataNormalizationMode.Raw);
            security.SetFeeModel(new ConstantFeeModel(0));
            assets.Add(security.Symbol);
        }
        SetBenchmark(_ => 0m);
    }

    public override void OnOrderEvent(OrderEvent e)
    {
        if (e.Status == OrderStatus.Filled)
            File.AppendAllText("fills.csv", $"{Time:yyyy-MM-dd},{e.Symbol.Value},{e.FillQuantity},{e.FillPrice}\n");
        else if (e.Status == OrderStatus.Invalid || e.Status == OrderStatus.Canceled)
            throw new Exception(e.ToString());
    }

    public override void OnData(Slice slice)
    {
        if (!assets.All(s => slice.Bars.ContainsKey(s))) return;
        int i = closes.Count;
        if (Time.ToString("yyyy-MM-dd") != dates[i]) throw new Exception($"Unexpected bar {Time}");
        var price = assets.Select(s => slice.Bars[s].Close).ToArray();
        closes.Add(price);
        var equity = Portfolio.TotalPortfolioValue;
        File.AppendAllText("nav.csv", $"{dates[i]},{equity}\n");
        bool exit = i == dates.Length - 2;
        if (i >= dates.Length - 1 || i < 63 || (!exit && (i-63)%21 != 0)) return;
        var scores = price.Select((p,j) => (p/closes[i-63][j]-1)*(reverse ? -1 : 1)).ToArray();
        var selected = Enumerable.Range(0, assets.Count).Where(j => scores[j]>0)
            .OrderByDescending(j => scores[j]).Take(2).ToHashSet();
        for (var j = 0; j < assets.Count; j++)
        {
            var target = !exit && selected.Contains(j) ? Math.Floor(equity*0.45m/price[j]) : 0;
            var qty = target - Portfolio[assets[j]].Quantity;
            if (qty != 0) MarketOnCloseOrder(assets[j], qty);
        }
    }
}
