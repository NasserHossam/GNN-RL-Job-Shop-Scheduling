# Builds docs\JSSP_GNN_RL_Presentation.pptx with PowerPoint (Windows, Office installed).
#   powershell -ExecutionPolicy Bypass -File scripts\make_slides.ps1
# -Preview <folder> also exports each slide as a PNG.
param([string]$Preview = "")
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$out = Join-Path $root "docs\JSSP_GNN_RL_Presentation.pptx"
$fig = Join-Path $root "figures"

function RGB($hex) { [Convert]::ToInt32($hex.Substring(4, 2) + $hex.Substring(2, 2) + $hex.Substring(0, 2), 16) }
$INK = "17233D"; $MUTED = "5C6475"; $BLUE = "257DE0"; $ORANGE = "F47230"; $TEAL = "00B894"
$GREY = "A7ADB8"; $TINT = "F1F4F9"; $WHITE = "FFFFFF"; $ICE = "C9D6F0"

function Box($s, $x, $y, $w, $h, $text, $size = 16, $color = $INK, [switch]$Bold, $align = 1, $font = "Calibri") {
    $t = $s.Shapes.AddTextbox(1, $x, $y, $w, $h)
    $f = $t.TextFrame
    $f.WordWrap = -1; $f.AutoSize = 0
    $f.MarginLeft = 0; $f.MarginRight = 0; $f.MarginTop = 0; $f.MarginBottom = 0
    $r = $f.TextRange
    $r.Text = ($text -join "`r")
    $r.Font.Name = $font; $r.Font.Size = $size; $r.Font.Color.RGB = RGB $color
    $r.Font.Bold = $(if ($Bold) { -1 } else { 0 })
    $r.ParagraphFormat.Alignment = $align
    $t
}
function Bullets($s, $x, $y, $w, $h, $items, $size = 16) {
    $t = Box $s $x $y $w $h $items $size
    $p = $t.TextFrame.TextRange.ParagraphFormat
    $p.Bullet.Visible = -1; $p.Bullet.Character = 8226; $p.SpaceAfter = 9
    $t.TextFrame.Ruler.Levels(1).FirstMargin = 0; $t.TextFrame.Ruler.Levels(1).LeftMargin = 14
}
function Card($s, $x, $y, $w, $h, $fill, $type = 5) {
    $c = $s.Shapes.AddShape($type, $x, $y, $w, $h)
    if ($type -eq 5) { $c.Adjustments.Item(1) = 0.08 }
    $c.Fill.ForeColor.RGB = RGB $fill; $c.Line.Visible = 0; $c.Shadow.Visible = 0
    $c
}
function Label($s, $x, $y, $w, $h, $fill, $text, $size = 15, $color = $WHITE) {
    $c = Card $s $x $y $w $h $fill
    $f = $c.TextFrame; $f.MarginLeft = 6; $f.MarginRight = 6; $f.WordWrap = -1
    $r = $f.TextRange; $r.Text = ($text -join "`r")
    $r.Font.Name = "Calibri"; $r.Font.Size = $size; $r.Font.Color.RGB = RGB $color
    $r.ParagraphFormat.Alignment = 2
}
function Picture($s, $path, $x, $y, $maxW, $maxH) {
    $p = $s.Shapes.AddPicture($path, 0, -1, $x, $y)
    $p.LockAspectRatio = -1
    $p.Width = $maxW
    if ($p.Height -gt $maxH) { $p.Height = $maxH }
    $p.Left = $x + ($maxW - $p.Width) / 2
}
function Grid($s, $x, $y, $widths, $rows, $rowH = 26, $size = 13) {
    $w = ($widths | Measure-Object -Sum).Sum
    $t = $s.Shapes.AddTable($rows.Count, $widths.Count, $x, $y, $w, $rowH * $rows.Count).Table
    for ($c = 0; $c -lt $widths.Count; $c++) { $t.Columns($c + 1).Width = $widths[$c] }
    for ($r = 0; $r -lt $rows.Count; $r++) {
        for ($c = 0; $c -lt $widths.Count; $c++) {
            $cell = $t.Cell($r + 1, $c + 1).Shape
            $cell.Fill.Solid()
            $cell.Fill.ForeColor.RGB = RGB $(if ($r -eq 0) { $INK } elseif ($r % 2) { $TINT } else { $WHITE })
            $tr = $cell.TextFrame.TextRange
            $tr.Text = [string]$rows[$r][$c]
            $tr.Font.Name = "Calibri"; $tr.Font.Size = $size
            $tr.Font.Color.RGB = RGB $(if ($r -eq 0) { $WHITE } else { $INK })
            $tr.Font.Bold = $(if ($r -eq 0) { -1 } else { 0 })
            $tr.ParagraphFormat.Alignment = $(if ($c -eq 0) { 1 } else { 2 })
        }
    }
}
function Slide($title, $notes, [switch]$Dark) {
    $s = $script:pres.Slides.Add($script:pres.Slides.Count + 1, 11)
    $s.FollowMasterBackground = 0
    $s.Background.Fill.Solid()
    $s.Background.Fill.ForeColor.RGB = RGB $(if ($Dark) { $INK } else { $WHITE })
    $t = $s.Shapes.Title
    $t.Left = 40; $t.Top = 26; $t.Width = 880; $t.Height = 62
    $r = $t.TextFrame.TextRange
    $r.Text = $title
    $r.Font.Name = "Cambria"; $r.Font.Size = 32; $r.Font.Bold = -1
    $r.Font.Color.RGB = RGB $(if ($Dark) { $WHITE } else { $INK })
    $r.ParagraphFormat.Alignment = 1
    $s.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = $notes
    $s
}

$wasRunning = [bool](Get-Process POWERPNT -ErrorAction SilentlyContinue)
$app = New-Object -ComObject PowerPoint.Application
$script:pres = $app.Presentations.Add(0)
try {
    $pres.PageSetup.SlideWidth = 960; $pres.PageSetup.SlideHeight = 540

    # 1 title
    $s = Slide "Scheduling a job shop while it breaks down" "Introduce the project: graph RL for a job shop where machines fail and jobs arrive late. Project 2 of the assignment." -Dark
    $s.Shapes.Title.Top = 130; $s.Shapes.Title.Height = 110; $s.Shapes.Title.TextFrame.TextRange.Font.Size = 44
    [void](Box $s 40 258 880 30 "Self-adaptive graph reinforcement learning for dynamic job-shop scheduling" 20 $ICE)
    [void](Box $s 40 390 880 80 @("Nasser Hossam", "Graph Neural Networks + Reinforcement Learning, Project 2") 16 $ICE)

    # 2 problem
    $s = Slide "Plans go stale when the shop changes" "A schedule made at the start of a shift can be poor after a breakdown. A solver can re-plan, but takes longer on big shops. The question is when a fast learned policy is worth its loss in quality. The scheduler never sees the future."
    Bullets $s 40 118 440 300 @("Each job visits every machine in its own order; a machine does one operation at a time", "Goal: finish all jobs as early as possible (makespan)", "Machines break down and jobs arrive late", "The scheduler learns of each event only when it happens") 18
    [void](Card $s 520 118 400 300 $TINT)
    [void](Box $s 545 142 350 26 "Research questions" 20 $INK -Bold)
    Bullets $s 545 184 350 225 @("Can a learned GNN policy beat dispatching rules, and how close is it to a solver?", "Does the graph help over the same agent without it?", "RL or imitating the solver?", "Does it work on bigger shops than it was trained on?", "When is it better than a time-limited solver?") 15
    Label $s 40 448 880 50 $INK "Simulated data: random shops with processing times 1-99, plus random breakdowns and late arrivals" 16

    # 3 graph
    $s = Slide "The shop as a graph that changes over time" "Operations and machines are nodes. Finished work leaves the graph and arriving jobs join it, so the policy sees only what is known now. The same network weights apply to any number of nodes, which is why it can run on larger shops."
    Picture $s (Join-Path $fig "graph_example.png") 30 110 540 380
    [void](Box $s 610 118 310 24 "Nodes" 20 $BLUE -Bold)
    Bullets $s 610 150 310 110 @("Unfinished operations of arrived jobs (12 features)", "Machines (7 features)") 15
    [void](Box $s 610 262 310 24 "Links (messages)" 20 $BLUE -Bold)
    Bullets $s 610 294 310 110 @("Previous and next operation of the same job", "Operation and the machine it needs") 15
    [void](Box $s 610 410 310 60 "Example: 3 jobs on 3 machines. The graph is heterogeneous and dynamic." 14 $MUTED)

    # 4 decision process
    $s = Slide "One decision: which job goes next on a free machine" "A machine may also wait for a job that is about to arrive. Allowing this improved the validation makespan from 998.7 to 965.9. Infeasible jobs are masked, and an independent validator checks every test schedule."
    $rows = @(("State", "Residual graph of known information only", $BLUE), ("Action", "Pick a waiting job, or reserve the machine for one that arrives soon", $BLUE), ("Transition", "Clock moves to the next decision; a broken machine pauses its operation", $BLUE), ("Reward", "Drop in a makespan lower bound; no discounting", $BLUE), ("Episode end", "Every operation completed", $BLUE), ("Feasibility", "Action masking; infeasible choices have probability zero", $BLUE))
    $y = 116
    foreach ($r in $rows) {
        Label $s 40 $y 170 50 $r[2] $r[0] 17
        [void](Card $s 222 $y 698 50 $TINT)
        [void](Box $s 242 ($y + 14) 660 24 $r[1] 17)
        $y += 62
    }

    # 5 method
    $s = Slide "Method: graph network, PPO, then self-improvement" "Three message-passing layers, hidden size 64. PPO first, then six rounds where the policy searches over its own simulated plans and learns to repeat the best ones. No solver is used. At decision time, search simulates 16 plans of the known world and follows the best."
    $steps = @(("Graph", "operations + machines"), ("3 GNN layers", "size 64"), ("Actor and critic", "masked softmax over jobs"), ("Action", "next job for the machine"))
    $x = 40
    for ($i = 0; $i -lt 4; $i++) {
        Label $s $x 124 190 82 $INK @($steps[$i][0], $steps[$i][1]) 16
        if ($i -lt 3) { [void](Card $s ($x + 200) 153 30 24 $GREY 33) }
        $x += 230
    }
    $cards = @(("1. PPO", "32 parallel shops, 300 iterations of 10 × 10 episodes with random disruptions", $BLUE), ("2. Self-improvement", "6 rounds: search over its own plans, then learn to repeat the best decisions", $BLUE), ("3. Search when it matters", "At each arrival or breakdown, simulate plans of the known world and follow the best", $TEAL))
    $x = 40
    foreach ($c in $cards) {
        [void](Card $s $x 250 280 190 $TINT)
        [void](Box $s ($x + 18) 270 244 50 $c[0] 20 $c[2] -Bold)
        [void](Box $s ($x + 18) 326 244 96 $c[1] 16)
        $x += 300
    }
    [void](Box $s 40 466 880 40 "Comparison model trained by imitating CP-SAT instead of RL: 600 instances, 30 epochs" 15 $MUTED)

    # 6 setup
    $s = Slide "Fair baselines, five seeds, unseen test shops" "All learned methods were trained on 10x10 shops with five seeds. Test instances come from separate random seeds. The gap is measured against a solver that knows the whole future, which no online method can generally reach."
    Grid $s 40 118 @(250, 300) @(@("Baseline", "What it shows"), @("Dispatching rules (7)", "Simple heuristics"), @("MLP + PPO", "RL without a GNN"), @("GNN, imitation", "GNN without RL"), @("GNN without some links", "Ablation"), @("Untrained GNN + search", "Is it learning or just sampling?"), @("CP-SAT re-planning", "Optimiser with the same information")) 36 15
    [void](Card $s 620 118 300 252 $TINT)
    [void](Box $s 640 134 260 24 "Protocol" 20 $INK -Bold)
    Bullets $s 640 172 260 190 @("Seeds 0-4, mean and std", "Paired differences, 95% CI", "6 scenarios up to 20 × 15", "Large shops: 30 × 20 and 50 × 20", "Model chosen on validation only") 15
    [void](Box $s 40 400 880 90 @("Main metric: gap to the hindsight optimum, a CP-SAT schedule that knows every arrival and breakdown in advance.", "Large shops have no known optimum, so they are compared by makespan.") 16 $MUTED)

    # 7 large shops
    $s = Slide "On the largest shops, RL beats a 1-second solver" "This is the main positive result, and it has limits. At 50x20 the GNN beats CP-SAT at 1 s, ties it at 5 s and loses at 15 s. At 30x20 it only ties at 1 s. Times are from one laptop."
    [void](Box $s 40 116 250 80 "4.3%" 66 $BLUE -Bold -font "Cambria")
    [void](Box $s 40 196 250 90 "shorter schedules than CP-SAT limited to 1 s, on 50 × 20 shops (95% CI ±0.9)" 16)
    [void](Box $s 40 292 250 40 "0.2 s" 34 $INK -Bold -font "Cambria")
    [void](Box $s 40 334 250 30 "per disruption" 16)
    Picture $s (Join-Path $fig "online_reaction_time.png") 305 100 625 280
    Grid $s 305 390 @(265, 180, 180) @(@("GNN + RL vs CP-SAT (negative = GNN better)", "30 × 20", "50 × 20"), @("1 s per re-plan", "+0.9 ±1.0%", "-4.3 ±0.9%"), @("5 s per re-plan", "+7.4 ±1.4%", "+0.1 ±1.3%"), @("15 s per re-plan", "+9.4 ±1.2%", "+4.1 ±1.3%")) 28 13

    # 8 small shops bar chart
    $s = Slide "Up to 20 × 15, the solver still wins" "10x10 with medium disruption. Learned policies cut the best rule's gap roughly in half, and search helps a lot. But CP-SAT needs only 0.06 s per re-plan here, so there is no reason to use a learned policy at this size."
    [void](Box $s 40 100 880 24 "Gap to hindsight optimum, 10 × 10 with medium disruption (%, lower is better)" 15 $MUTED)
    $bars = @(("CP-SAT re-planning", 2.99, $TEAL), ("GNN imitation + search", 4.72, $BLUE), ("MLP RL + search", 5.31, $ORANGE), ("GNN RL + search", 5.40, $BLUE), ("GNN imitation", 7.24, $BLUE), ("GNN RL", 8.02, $BLUE), ("MLP RL", 8.37, $ORANGE), ("Best rule (FDD/MWKR)", 13.97, $GREY))
    $y = 140
    foreach ($b in $bars) {
        [void](Box $s 40 ($y + 4) 210 20 $b[0] 15 $INK -align 3)
        [void](Card $s 264 $y (36 * $b[1]) 26 $b[2] 1)
        [void](Box $s (272 + 36 * $b[1]) ($y + 4) 70 20 ("{0:N1}" -f $b[1]) 15)
        $y += 40
    }
    [void](Box $s 264 470 560 20 "Blue: GNN. Orange: no GNN. Mean of five seeds." 13 $MUTED -align 3)

    # 9 ablation and generalisation
    $s = Slide "The graph matters more as shops grow" "With search, GNN and MLP are equal on 10x10, and the GNN pulls ahead at larger sizes it never saw. In the ablation, removing any link type makes results worse. The ablation used imitation training only."
    [void](Box $s 40 112 430 24 "Ablation (10 × 10 medium, imitation)" 18 $INK -Bold)
    Grid $s 40 148 @(290, 140) @(@("Model", "Gap (%)"), @("Full graph", "7.24"), @("Without job links", "7.87"), @("Without machine links", "8.20"), @("No message passing (MLP)", "8.45")) 34 15
    [void](Box $s 500 112 420 24 "GNN minus MLP, both with search" 18 $INK -Bold)
    Grid $s 500 148 @(200, 220) @(@("Shop size", "Gap points (95% CI)"), @("6 × 6", "-0.4 ±0.3"), @("10 × 10 (training size)", "+0.1 ±0.3"), @("15 × 15", "-0.9 ±0.5"), @("20 × 15", "-1.3 ±0.4")) 34 15
    [void](Card $s 40 350 880 140 $TINT)
    Bullets $s 62 372 836 110 @("Heavier disruption than in training (10 breakdowns, half the jobs late): gaps stay close to the medium case", "Negative results: self-improvement and PPO fine-tuning gave no measurable test gain", "RL without a solver comes close to imitating one") 16

    # 10 public benchmark and recovery
    $s = Slide "Unseen public benchmarks: the GNN beats every rule" "Taillard's 80 instances, no retraining, static. The solver is still much better on small instances. On 100x20 the policy beats a 10-second solve. Those instances have no listed best value, so a lower bound is used. Recovery: rules are delayed least only because their schedules are long and slack."
    [void](Box $s 40 108 880 24 "Taillard, mean gap to best known makespan (%, lower is better)" 15 $MUTED)
    Grid $s 40 140 @(280, 120, 120, 120, 120, 120) @(@("Method", "15 × 15", "30 × 20", "50 × 20", "100 × 20", "All 80"), @("CP-SAT, 10 s", "0.7", "9.7", "9.8", "6.7", "6.0"), @("GNN RL + search", "10.8", "15.6", "9.4", "3.3", "10.7"), @("GNN RL", "13.4", "18.3", "11.2", "4.5", "12.8"), @("MLP RL", "15.2", "22.2", "16.5", "9.6", "16.6"), @("Best rule (FDD/MWKR)", "21.4", "28.6", "20.8", "10.6", "21.4")) 30 14
    [void](Card $s 40 344 880 146 $TINT)
    [void](Box $s 62 358 836 24 "Recovery from one breakdown (10 × 10, 100 shops)" 18 $INK -Bold)
    Bullets $s 62 392 836 90 @("Delay to the finish: CP-SAT re-planning 14.4, GNN RL 8.2, best rule 4.0 time units", "Final makespan with the breakdown: CP-SAT 826, GNN RL 901, best rule 947", "A small delay reflects slack in a long schedule, not a better recovery") 15

    # 11 conclusion
    $s = Slide "What we learned and what is still missing" "Close with the honest summary: useful only for large shops with tight time limits. Name the limits before the examiner does." -Dark
    $cols = @(("Conclusions", @("Learned policies beat dispatching rules at every tested size", "Useful over a solver only on large shops that need an answer at once", "Planning at decision time was the biggest improvement")), ("Limitations", @("Synthetic data, exact processing times", "No tardiness or utilisation; recovery tested for one breakdown", "Large-shop test has 10-15 instances per size")), ("Future work", @("Benchmarks with disruptions", "Train on mixed shop sizes", "Warm-start the solver with the policy", "Uncertain times and due dates")))
    $x = 40
    foreach ($c in $cols) {
        [void](Card $s $x 120 280 300 $WHITE)
        [void](Box $s ($x + 18) 140 244 26 $c[0] 20 $BLUE -Bold)
        Bullets $s ($x + 18) 184 244 260 $c[1] 16
        $x += 300
    }

    # 12 reproducibility
    $s = Slide "Code, reproducibility and references" "Point to the README and the run commands. State the AI assistance openly."
    [void](Card $s 40 116 880 150 $TINT)
    [void](Box $s 62 134 836 120 @("python -m pytest -q tests", "python scripts/run_online_experiments.py --seeds 0 1 2 3 4", "python evaluate_online.py --models ""runs/on-*_10x10_s*/best.pt"" --search ""runs/on-*exit-*_10x10_s*/best.pt""", "python evaluate_taillard.py", "python evaluate_recovery.py") 13 $INK -font "Courier New")
    [void](Box $s 40 290 880 24 "Python, PyTorch, Gymnasium, OR-Tools CP-SAT. Code and materials written with AI assistance (Claude)." 15 $MUTED)
    [void](Box $s 40 330 880 24 "Key references" 18 $INK -Bold)
    Bullets $s 40 362 880 140 @("Zhang et al. (2020). Learning to dispatch for job shop scheduling via deep RL. NeurIPS.", "Schulman et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.", "Xu et al. (2019). How powerful are graph neural networks? ICLR.", "Anthony et al. (2017). Thinking fast and slow with deep learning and tree search. NeurIPS.", "Giffler & Thompson (1960). Algorithms for solving production-scheduling problems. Operations Research.") 14

    foreach ($sl in $pres.Slides) {
        if ($sl.SlideIndex -gt 1) {
            $color = $(if ($sl.SlideIndex -eq 11) { $ICE } else { $MUTED })
            [void](Box $sl 870 510 60 18 ([string]$sl.SlideIndex) 12 $color -align 3)
        }
    }
    $pres.SaveAs($out, 24)
    if ($Preview) {
        New-Item -ItemType Directory -Force $Preview | Out-Null
        foreach ($sl in $pres.Slides) { $sl.Export((Join-Path $Preview ("slide{0:D2}.png" -f $sl.SlideIndex)), "PNG", 960, 540) }
    }
    "saved $out with $($pres.Slides.Count) slides"
}
finally {
    $pres.Close()
    if (-not $wasRunning) { $app.Quit() }
}
