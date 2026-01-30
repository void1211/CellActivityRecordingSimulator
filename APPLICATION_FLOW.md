# Cell Activity Recording Simulator - アプリケーションフロー

## 1. アプリケーション起動

### エントリーポイント
- `gui_main_qt.py` → `main_window_qt.main()` → `QApplication` と `MainWindow` を初期化

### メインウィンドウの初期化
- **レイアウト**: 2x2グリッド
  - 左上: 設定セクション（実験ディレクトリ、条件ディレクトリ、設定ボタン）
  - 右上: プロットセクション（タブ: 細胞配置、電極配置、統合プロット、信号プロット）
  - 左下: 実行/停止セクション（実行ボタン、停止ボタン、プログレスバー）
  - 右下: ログセクション（ログ表示、クリアボタン）

## 2. 設定とデータの準備

### 2.1 実験ディレクトリの選択
- ユーザーが「参照」ボタンで実験ディレクトリを選択
- `_browse_example_dir()` → `QFileDialog.getExistingDirectory()`
- `_on_example_dir_changed()` → 条件ディレクトリの自動検出

### 2.2 条件ディレクトリの選択/作成
- **既存条件の検出**: `_refresh_conditions()` → `condition*` パターンで検索
- **条件の選択**: `condition_combo` から選択 → `_on_condition_changed()`
- **新規作成**: 「新規作成」ボタン → `_create_new_condition()` → ディレクトリ作成

### 2.3 設定ファイルの自動読み込み
- 条件ディレクトリが選択されると `_load_existing_files()` が呼ばれる
- 以下のファイルを自動検出・読み込み:
  - `settings.json` → `self.loaded_settings`
  - `cells.json` → `self.loaded_cells_data`
  - `probe.json` → `self.loaded_probe_data`
- ファイル状態を表示（読み込み済み/ファイルあり/ファイルなし）

### 2.4 設定ウィンドウの開閉
- **設定を開く**: `_open_settings()` → `SettingsApp` ウィンドウを開く
  - 初期データ: `self.loaded_settings` を渡す
  - 保存パス: `{example_dir}/{condition_dir}/settings.json`
  - 保存コールバック: `_load_existing_files()` + `_update_plots()`
- **細胞配置を開く**: `_open_cells_config()` → `CellsApp` ウィンドウを開く
  - 初期データ: `self.loaded_cells_data` を渡す
  - 保存パス: `{example_dir}/{condition_dir}/cells.json`
  - 保存コールバック: `_load_existing_files()` + `_update_plots()`
- **電極配置を開く**: `_open_probe_config()` → `ProbeApp` ウィンドウを開く
  - 初期データ: `self.loaded_probe_data` を渡す
  - 保存パス: `{example_dir}/{condition_dir}/probe.json`
  - 保存コールバック: `_load_existing_files()` + `_update_plots()`

### 2.5 プロットの自動更新
- 設定ファイル読み込み時: `_update_plots()` → 配置プロットを更新
- 設定ウィンドウ保存時: コールバックで `_update_plots()` → 配置プロットを更新
- 設定ウィンドウ閉鎖時: `destroyed` シグナルで `_update_plots()` → 配置プロットを更新

## 3. シミュレーション実行

### 3.1 実行前の検証
- `_run_simulation()` が呼ばれる
- 実験ディレクトリと条件ディレクトリが設定されているか確認
- 既に実行中でないか確認

### 3.2 バックグラウンドスレッドの起動
- `SimulationThread` を作成・起動
- 標準出力/標準エラーをキャプチャしてGUIログに表示
- tqdmプログレスバーを適切に処理（改行を抑制）

### 3.3 シミュレーション処理（CLI経由）
- `cli.main()` が呼ばれる
- `Simulator.run()` が実行される:
  1. 設定ファイルの読み込み（`Settings.load()`）
  2. 細胞データの読み込み（`cells.json`）
  3. 電極データの読み込み（`probe.json`）
  4. ノイズ生成（背景活動細胞の生成）
  5. スパイク活動の生成（テンプレート生成）
  6. 信号生成（各チャンネルに信号を追加）
  7. データ保存（`cars/` ディレクトリに保存）

### 3.4 データ保存
- `save_recording_data()` が呼ばれる
- 以下のファイルが `{condition_dir}/cars/` に保存される:
  - `signalRaw.npy`, `signalFiltered.npy`, `signalNoise.npy`, `signalSpike.npy`, `signalDrift.npy`, `signalPowerNoise.npy`, `signalBGNoise.npy`
  - `unit_ids.npy`, `unit_positions.npy`, `spike_times.npy`, `spike_amplitudes.npy`, `spike_templates.npy`
  - `contact_ids.npy`, `contact_positions.npy`
  - その他のメタデータ

### 3.5 シミュレーション完了
- `_simulation_finished()` が呼ばれる
- 成功時: `_load_signal_data()` → 信号データを読み込んでプロットに表示
- UI状態をリセット（実行ボタンを有効化、停止ボタンを無効化）

## 4. プロット表示

### 4.1 配置プロット（自動更新）
- **細胞配置タブ**: 3D散布図で細胞位置を表示
- **電極配置タブ**: 3D散布図で電極位置を表示
- **統合プロットタブ**: 細胞と電極を同時に表示
- 設定ファイル読み込み時、保存時、ウィンドウ閉鎖時に自動更新

### 4.2 信号プロット（シミュレーション後）
- **波形タブ**: 各チャンネルの波形を重ねて表示（オフセット付き）
- **カラーマップタブ**: 時間×チャンネルの2Dカラーマップ表示
- **信号タイプ選択**: raw, filtered, noise, spike, drift, power, background
- **時間スクロール**: スライダーと数値入力で時間範囲を変更
- **ナビゲーションツールバー**: matplotlib標準ツールでズーム・パン可能

## 5. データフロー図

```
[ユーザー操作]
    ↓
[実験ディレクトリ選択] → [条件ディレクトリ選択/作成]
    ↓
[設定ファイル自動読み込み]
    ├─ settings.json → SettingsApp で編集可能
    ├─ cells.json → CellsApp で編集可能
    └─ probe.json → ProbeApp で編集可能
    ↓
[配置プロット自動更新]
    ↓
[実行ボタン] → [SimulationThread 起動]
    ↓
[CLI経由でシミュレーション実行]
    ├─ 設定読み込み
    ├─ 細胞・電極データ読み込み
    ├─ ノイズ生成
    ├─ スパイク生成
    ├─ 信号生成
    └─ データ保存（cars/ ディレクトリ）
    ↓
[シミュレーション完了]
    ↓
[信号データ自動読み込み] → [信号プロット表示]
```

## 6. 主要なデータ構造

### 設定データ
- `settings.json`: シミュレーション設定（基本設定、スパイク設定、ノイズ設定など）
- デフォルト値とマージされる（欠けているパラメータは自動補完）

### 配置データ
- `cells.json`: `{"id": [...], "x": [...], "y": [...], "z": [...]}`
- `probe.json`: `{"id": [...], "x": [...], "y": [...], "z": [...]}`

### 信号データ
- `signalRaw.npy`: 形状 `(num_channels, num_samples)` の int16配列
- その他の信号タイプも同様の形式

## 7. ウィンドウ管理

### メインウィンドウ
- 常に表示
- 設定、細胞配置、電極配置の各ウィンドウを管理

### 子ウィンドウ（設定、細胞、電極）
- 開閉可能
- 閉じたときに自動的にメインウィンドウの状態を更新
- 保存時にコールバックでメインウィンドウを更新

## 8. ログと進捗表示

### ログ表示
- 標準出力/標準エラーをキャプチャ
- tqdmプログレスバーを適切に処理（同じ行で更新）
- ANSIエスケープシーケンスを除去

### 進捗表示
- プログレスバー（不定型）
- ステータスバーにメッセージ表示
