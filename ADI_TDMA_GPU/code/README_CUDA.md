# SIMPLE ADI–TDMA：CUDA 多區塊版

原有四個 CPU 檔案維持不變。新增：

- `cuda_solver.cu`：實際在 GPU 上執行的 CUDA C++ 核心。
- `run_cuda.py`：CUDA Toolkit 的 NVRTC 即時編譯與 CUDA Driver API 啟動器。
- `verify_cuda.py`：重新編譯原 CPU 程式，比較相同迭代數的完整交錯場。
- `benchmark_cuda.py`：依序比較單區塊與多區塊，效能測試不互相重疊。

這不是 NumPy／CPU 求解，也不是 CUDA 模擬器。Python 只負責設定、啟動、每 100 次迭代取得摘要與最後輸出；NumPy 只用於主機端緩衝及輸出。無需 CuPy、Numba 或 MSVC。需 NVIDIA 驅動、CUDA Toolkit、Windows Python 與 NumPy。

## 本機執行

### 非均勻網格

`--rx`、`--ry` 為各方向的拉伸比（預設 1 = 均勻）。格寬從兩側牆面向中央每格放大 $r$ 倍，與 CPU 版 `cavity_mesh.hpp` 相同。`--nx`、`--ny`、`--rx`、`--ry` 可各自不同。網格在主機端一次建好，之後所有係數與殘差都由該幾何陣列計算。拉伸網格的輸出檔名會加上 `_rx=…_ry=…`；均勻網格檔名不變。

```powershell
& $py .\run_cuda.py --scheme quick --nx 81 --ny 81 --rx 1.0443 --ry 1.0443 --re 5000 --fixed-gamma 1 --alpha-u 0.5 --alpha-p 0.1 --anderson-depth 8 --anderson-interval 20 --tolerance 1e-8
```

已驗證：均勻網格與改寫前的 GPU 結果迭代數相同、場差 $\sim10^{-16}$；非均勻網格與 CPU 版相比，$N=81$、$r=1.0443$、Re=5000 迭代數 9,152 對 9,151，場最大差相對量級 $\sim10^{-12}$。

### 預設參數

`--alpha-u` 預設為 0.5、`--alpha-p` 預設為 0.1。

### 使用 Anderson 加速（已驗證的 QUICK 設定）

CPU 版已驗證的設定是：完整 QUICK（不用接續法，`--fixed-gamma 1`）、$\alpha_U=0.5$、$\alpha_P=0.1$、Anderson 深度 8、每 20 次迭代提案一次。GPU 版以相同參數執行：

```powershell
cd 'C:\Users\Ping\Documents\gdrive\My Drive\Computational_Fluid_Dynamics\assignment_3\ADI_TDMA_GPU'
$py = 'C:\Users\Ping\.local\share\opencode\scientific-python\Scripts\python.exe'

# QUICK, N=81, Re=5000（實測約 13,800 輪、約 90 秒）
& $py .\run_cuda.py --scheme quick --nx 81 --ny 81 --re 5000 --backend multi --blocks 11 --threads 32 --line-lanes 8 --fixed-gamma 1 --alpha-u 0.5 --alpha-p 0.1 --anderson-depth 8 --anderson-interval 20 --tolerance 1e-8

# QUICK, N=161, Re=5000
& $py .\run_cuda.py --scheme quick --nx 161 --ny 161 --re 5000 --backend multi --blocks 21 --threads 32 --line-lanes 8 --fixed-gamma 1 --alpha-u 0.5 --alpha-p 0.1 --anderson-depth 8 --anderson-interval 20 --tolerance 1e-8

# MINMOD 同設定（尚未驗證收斂）
& $py .\run_cuda.py --scheme minmod --nx 81 --ny 81 --re 5000 --backend multi --blocks 11 --threads 32 --line-lanes 8 --fixed-gamma 1 --alpha-u 0.5 --alpha-p 0.1 --anderson-depth 8 --anderson-interval 20 --tolerance 1e-8
```

區塊與線 lanes 的數值分別為：N=81 用 11 區塊、N=161 用 21 區塊（即 `ceil(N/8)`，RTX 2060 的 30 個 SM 足夠），每區塊 32 執行緒、8 個線 lanes。這與自動選擇的結果相同，尚未做效能調校；若要找最快組合，需另外比較。

- `--anderson-depth 0`（預設）關閉 Anderson，行為與加入前逐位相同（已對 17x9、41x41 比對）。
- Anderson 在主機端進行：每個提案視窗結束時下載 u、v、p，計算提案後，上傳並以 GPU 的 `evaluate` 核心重算原始方程殘差。只有動量殘差下降、且連續性殘差未明顯增加時才接受。
- 提案視窗與 CPU 版相同：從 0 開始，每 `--anderson-interval` 次迭代提案一次；換階時清除歷史並重新開始視窗。
- `run_metrics.json` 的 `anderson` 欄位記錄接受與拒絕次數，以及主機端欄位傳輸次數。
- Anderson 開啟時每 20 次迭代需要一次主機同步與欄位傳輸，因此單次執行速度低於純 GPU 迭代；但總輪數較少，實測仍較快。

### 快速開始：41x41、Re5000

開啟 PowerShell，先切換到程式目錄，再執行：

```powershell
cd 'C:\Users\Ping\Documents\gdrive\My Drive\Computational_Fluid_Dynamics\assignment_3\ADI_TDMA_GPU'

$py = 'C:\Users\Ping\.local\share\opencode\scientific-python\Scripts\python.exe'

& $py .\run_cuda.py --scheme minmod --nx 41 --ny 41 --re 5000 --backend multi --blocks 8 --threads 32 --line-lanes 8
```

這會使用本機 RTX 2060 執行 MINMOD，採用 8 個區塊，每區塊 32 個執行緒，其中 8 個負責 TDMA 線求解。每 100 次 SIMPLE 迭代輸出一次殘差；不需先執行 benchmark 或手動編譯，啟動器會自動即時編譯 CUDA 核心。

### 切換 QUICK 或修改案例

QUICK 將 `--scheme minmod` 改為 `--scheme quick`：

```powershell
& $py .\run_cuda.py --scheme quick --nx 41 --ny 41 --re 5000 --backend multi --blocks 8 --threads 32 --line-lanes 8
```

修改網格用 `--nx`、`--ny`，修改雷諾數用 `--re`。例如 321x321、Re5000：

```powershell
& $py .\run_cuda.py --scheme minmod --nx 321 --ny 321 --re 5000 --backend multi --blocks 30 --threads 32 --line-lanes 16
```

| 參數 | 意義 |
|---|---|
| `--scheme minmod`／`quick` | 對流離散格式 |
| `--nx`、`--ny` | x、y 方向網格數 |
| `--re` | 此模型的帶正負號上蓋速度，其絕對值為雷諾數 |
| `--backend multi` | 使用多區塊 GPU 求解 |
| `--blocks` | 區塊數，不必修改原始碼 |
| `--threads` | 每區塊的執行緒總數 |
| `--line-lanes` | 每區塊負責解 TDMA 線的執行緒數 |

上述區塊配置來自本機短測的候選結果，不保證所有格式與案例都最佳。不指定 `--blocks` 或指定 `--blocks 0` 時，程式會依硬體與線數自動選擇；目前尚未自動套用 benchmark 的候選配置，因此 N41 預設為 6 個區塊，而不是範例手動指定的 8 個。

### 正常求解與輸出

正常求解不需加 `--fixed-gamma` 或 `--metrics-only`，也不是執行原本的 `.cpp`。預設使用接續法逐步加入完整高階修正。

每次執行會在 `results/<時間>_<scheme>/` 建立獨立結果目錄：

- `.plt`：Tecplot 場與殘差歷程。
- `final_state.dat`：包含虛格的完整速度、壓力場。
- `run_metrics.json`：收斂狀態、迭代數與執行時間；以此確認是否真正收斂。

預設選取 CUDA device 0；啟動時列出實際 GPU。這台機器是 RTX 2060，CUDA Toolkit 12.1，以 `compute_75` 即時編譯。不使用 `--use_fast_math`，關閉浮點乘加融合以利與原 CPU 實作比對。

此程式沿用原模型 `rho=mu=L=1`，所以 `--re 5000` 代表上蓋速度為 5000，不是擅自更換成黏度 1/5000 的另一套尺度。

預設 `--backend multi`。舊單區塊版本保留為 `--backend single`，共用相同離散與線求解程式，方便等工作量比較。多區塊版使用 Toolkit 的 `cooperative_groups.h`，仍不需要 MSVC。

## 演算法與資料駐留

- `double` 精度、QUICK／MINMOD 延遲修正、反射虛格、欠鬆弛及 ADI shift 沿用 CPU 版。
- 保留 gamma = 0、0.25、0.5、0.75、1 的接續法。中間階段殘差門檻為 `1e-4`，最終為 `1e-8`，兩項殘差都必須達標。
- 每次 SIMPLE 的動量預測用 3 個 ADI cycle；壓力修正每次最多 200 個 cycle，相對殘差目標為 0.005，包含參考格。
- 每條線由一個執行緒執行 Thomas 前消去與回代，不用 PCR。不同線同時執行；先完整完成 x，再執行 y。
- 以連續配置保存場、方向係數及預分解結果。前消去直接寫入目的場，不使用共用的單條 `work.line`。
- 逐格工作分配給整個網格的執行緒；線求解另外使用每區塊少量有效線執行緒，避免 41 條線全落到第一個區塊。
- 方向之間使用合法的協作網格同步 `cooperative_groups::this_grid().sync()`，不是把 `__syncthreads()` 誤當跨區塊同步，也不是自製自旋屏障。
- 所有組裝、TDMA、壓力基準平移、修正、邊界、殘差、gamma 切換及最終收斂判斷都在 GPU。
- 正常迭代每次啟動（預設 5 次迭代）下載 20 個統計量，沒有每個 pressure cycle 的主機端同步或資料傳輸；每 100 次報告一次殘差。提前收斂會在裝置端停止，主機取得實際停止輪次。開啟 Anderson 時，另外每 `--anderson-interval` 次迭代傳輸一次完整 u、v、p。
- 最後才下載 u、v、p，包括虛格。報告歷程只保存每 100 次及最後一筆；不輸出每個迭代的完整場。

### 多區塊配置與限制

啟動時查詢硬體 SM 數、協作式啟動能力，並以目前已編譯核心的實際駐留容量檢查區塊數。RTX 2060 本機回報 30 個 SM，支援協作式啟動。不同區塊負責不同資料，不會重複求解同一條線。

本版沒有拆成大量獨立核心；透過 cooperative launch，能在同一核心內安全使用多區塊並同步，降低壓力迭代的主機啟動成本，保留每個 cycle 的裝置端收斂檢查。最大／最小值採執行緒束、區塊、網格三級歸約。

壓力殘差以尚未覆寫、但已扣除相同基準的值計算；歸約同步完成所有鄰格讀取後，才真正平移場量。這能合併同步，不改變每個 cycle 的基準處理與停止條件。

`--blocks` 可指定區塊數，預設從網格與硬體選擇。`--threads` 可設 32、64、128、256；`--line-lanes` 可設每區塊負責線的執行緒數 4、8、16、32，其餘執行緒仍參與逐格操作與同步。這些不是 SM 數量，實際分配由 GPU 排程器決定。

metrics 額外保存區塊數、硬體 SM 數及最後一次啟動的 SM ID 快照。SM ID 不必連號；不同 ID 的數量只能證明分配到多個 SM，不代表整段時間的 SM 利用率。

目標網格範圍為 11–321，並保留更小的邊界回歸測試。小網格的線內遞推與全域同步仍可能抵銷收益；不能保證所有 N、區塊數或 GPU 都更快。只增加區塊數也不保證加速。

不支援協作式啟動的 GPU／驅動會明確報錯，可手動使用 `--backend single`；不會偷偷使用不安全的同步。

每次核心預設執行 5 次 SIMPLE，連續啟動到 100 次才讀摘要。任一維度達 161 時自動縮為每次啟動 1 次，降低 Windows 顯示驅動逾時風險；不因此增加摘要傳輸。這不是通用的大型網格／HPC 求解器。

## 輸出與選項

預設輸出到 `results/<時間>_<scheme>/`，指定 `--output` 時目錄必須尚不存在，避免覆寫舊結果。

- `final_state.dat`：與原 CPU 相同的 `SIMPLE_STAGGERED_V1` 格式。
- `*_cuda_adi_tdma_*.plt`：Tecplot ASCII 場與殘差歷程。未收斂但場仍有限時也會輸出，須以 metrics 判斷成功與否。
- `run_metrics.json`：收斂與失敗原因、時間、殘差、迭代與傳輸量。

`wall_seconds` 是迭代迴圈的主機牆鐘時間，包含必要摘要同步／列印，不含即時編譯與最後場輸出；`compile_seconds` 另列。不是純 GPU kernel 計時。

其他選項：`--max-iterations`、`--momentum-sweeps`、`--pressure-sweeps`、`--alpha-u`、`--alpha-p`、`--tolerance`、`--stage-tolerance`。`--fixed-gamma 1` 可關閉接續法，但不保證 Re5000 直接使用完整高階項會收斂。

`--metrics-only` 用於不下載／輸出完整場的短效能測試；`--no-tecplot` 則仍保存 checkpoint 與 metrics，只跳過較大的 Tecplot 文字檔。

成功收斂回傳 0；達迭代上限、數值或 CUDA 錯誤回傳非零。不把達壓力內迭代上限誤當外迭代收斂。

## CPU／GPU 回歸驗證

```powershell
& $py .\verify_cuda.py
& $py .\verify_cuda.py --striding-only --output .\results\verification_striding_new
```

預設使用 `C:\mingw64\bin\g++.exe`。對兩種格式，分別測試 2x2 零流、2x3、17x9、9x17 反向上蓋，以及 41x41 Re5000；每種案例都測預設接續法與固定 gamma=1，共 20 例，避免只驗證到初始的一階迎風階段。CPU 與 GPU 都使用最多 100 次 SIMPLE，比對實際停止輪次及含虛格的完整 u、v、p 場。結果寫入 `results/verification/comparison.json`；目錄已存在時用 `--output` 指定新位置。

## 多區塊效能與範圍測試

```powershell
& $py .\benchmark_cuda.py
& $py .\verify_cuda.py --range-only --iterations 20 --output .\results\verification_range_new
```

benchmark 預設對 11、41、81、161、321 執行相同的 100 次 SIMPLE、Re5000、固定 gamma=1；比較單區塊與 2／4／8／16／30 區塊，檢查壓力 cycle 數及殘差一致。這不是完整收斂測試；計時排除即時編譯與場輸出。測試時不要同時執行其他 GPU 工作。

多區塊結果見 `results/benchmark_multiblock_tuning/REPORT.md`。`TEST_RESULTS.md` 保留第一版歷史結果，不可混為本次效能基準。
