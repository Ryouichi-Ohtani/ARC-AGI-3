from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional, Set, Tuple
import random
import numpy as np


# matplotlib をインポート（可視化用）
try:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
except ImportError:
    print("matplotlib is not installed, plots will not be available")

# 32ビット整数の最大値を無限大として使用
INFINITY = np.iinfo(np.int32).max


# 注: ここで選択されたすべてのデータ形式は粗いため、後で最適化される
# エッジのデータ構造を定義（ノード間の接続情報を保持）
edge_dtype = np.dtype([
    ("group", "i4"), # 0インデックスのグループID
    ("result", "i4"), # 成功時1、失敗時-1、未テスト時0
    ("target", "U32"), # ターゲットノードのハッシュ名、未テストまたは失敗時は""
    ("distance", "i4"), # フロンティアノードまでの距離、0はnextノードがフロンティア
    ("errors", "i4"), # これまでのエラー数
])

def format_struct_table(arr):
    """
    構造化配列をテーブル形式の文字列に変換する関数
    インデックス付きの見やすい表形式でデータを表示
    """
    names = ("idx",) + arr.dtype.names
    cols = []
    for name in names:
        if name == "idx":
            cols.append([str(i) for i in range(len(arr))])
        else:
            cols.append([str(r[name]) for r in arr])
    widths = [max(len(n), *(len(v) for v in col)) for n, col in zip(names, cols)]
    header = " | ".join(n.ljust(w) for n, w in zip(names, widths))
    sep = "-+-".join("-"*w for w in widths)
    lines = []
    for i in range(len(arr)):
        line = " | ".join(cols[j][i].ljust(widths[j]) for j in range(len(names)))
        lines.append(line)
    return "\n".join([header, sep, *lines])

@dataclass
class NodeInfo:
    """
    グラフのノード（状態）の情報を管理するクラス
    ノードがどの候補を持っているか、テスト済みの結果などを記録
    """
    name: Hashable  # ノードの識別名

    total_candidates: int # 存在する候補の総数
    num_groups: int = 1 # FIXME: 使用されない
    active_group: int = 0  # 現在アクティブなグループID

    # グループ別の未テスト候補IDのセット
    group2remaining_candidate_ids: List[Set[int]] = field(default_factory=list)

    # エッジのテスト結果データ（構造化配列）
    edge_data: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=edge_dtype))

    error_threshold: int = 3  # エラーの許容回数
    closed: bool = False # ノードのすべての候補がテスト完了したか
    distance: float | None = 0 # TODO: どのように初期化されるのか？

    def __post_init__(self):
        """初期化後の処理"""
        assert self.name is not None, "Node name must be provided"

        # グループが複数ある場合の検証
        if self.num_groups > 1 and self.group2remaining_candidate_ids is None:
            raise ValueError("group2remaining_candidate_ids must be provided if num_groups > 1")

        # グループが1つの場合は、すべての候補を初期グループに入れる
        if self.num_groups == 1 and self.group2remaining_candidate_ids is None:
            self.group2remaining_candidate_ids = [set(range(self.total_candidates))]

        # リストがセットのリストになっていることを確認
        self.group2remaining_candidate_ids = [set(r_c_ids) for r_c_ids in self.group2remaining_candidate_ids]

        # エッジデータの初期化
        self.edge_data = np.zeros(self.total_candidates, dtype=edge_dtype)
            
        # 各グループの候補に対してグループIDを設定
        for group_id, remaining_candidate_ids in enumerate(self.group2remaining_candidate_ids):
            self.edge_data["group"][list(remaining_candidate_ids)] = group_id

    @property
    def has_open(self) -> bool:
        """未テストのエッジが≥1個隠れているかチェック"""
        return len(self.tested) < self.total_candidates

    def record_test(self, edge_idx: int, success: int, target_node: Hashable | None = None) -> bool:
        """
        エッジのテスト結果を記録する
        
        Args:
            edge_idx: エッジのインデックス
            success: 1=成功, -1=エラー, 0=失敗
            target_node: 成功時のターゲットノード
            
        Returns:
            ノードが閉じられたかどうか
        """
        edge_group_id = self.edge_data[edge_idx]["group"]

        # テスト前にエッジが未テスト状態であることを確認
        assert self.edge_data["result"][edge_idx] == 0 and \
            self.edge_data["target"][edge_idx] == "" and \
            self.edge_data["distance"][edge_idx] == 0, \
            "アサート... テストを記録する前にエッジの結果は未テスト状態でなければならない"

        # エラーの場合
        if success == -1:
            self.edge_data["errors"][edge_idx] += 1
            # エラー回数が閾値に達したかチェック
            if self.edge_data["errors"][edge_idx] >= self.error_threshold:
                self.edge_data["errors"][edge_idx] = 0
                new_group_id = edge_group_id + 1
                # さらに高いグループがない場合は失敗扱い
                if new_group_id > self.num_groups - 1:
                    self.group2remaining_candidate_ids[edge_group_id].discard(edge_idx)
                    self.edge_data["result"][edge_idx] = -1
                    self.edge_data["distance"][edge_idx] = INFINITY
                    return True
                else:
                    # 次のグループに移す
                    self.edge_data["group"][edge_idx] = new_group_id
                    self.group2remaining_candidate_ids[new_group_id].add(edge_idx)
                    self.group2remaining_candidate_ids[edge_group_id].discard(edge_idx)
            return False

        # グループから候補を削除
        self.group2remaining_candidate_ids[edge_group_id].discard(edge_idx)

        # テスト成功時
        if success == 1:
            self.edge_data["target"][edge_idx] = str(target_node)
            # 注: 距離はGraphExplorerクラスで管理されている
            self.edge_data["distance"][edge_idx] = -1
            self.edge_data["result"][edge_idx] = 1
        # テスト失敗時
        elif success == 0:
            self.edge_data["distance"][edge_idx] = INFINITY
            self.edge_data["result"][edge_idx] = -1

        return True

    def has_open_group(self, group_id: int) -> bool:
        """
        このノードが*group_id*以下に属する未テストのエッジを
        少なくとも1つ持っているかチェック
        """
        for i in range(group_id+1):
            if len(self.group2remaining_candidate_ids[i]) > 0:
                return True
        return False
    
    def __repr__(self) -> str:
        """ノード情報の文字列表現"""
        edge_data_repr = format_struct_table(self.edge_data)

        return f"""NodeInfo:
name={self.name},
total_candidates={self.total_candidates},
num_groups={self.num_groups},
distance={self.distance},
closed={self.closed},
{edge_data_repr}
"""


class GraphExplorer:
    """
    グラフを探索するメインクラス
    ノード間の接続を学習し、フロンティア（テスト可能なノード）を管理する
    """

    def __init__(
        self,
        start_node: Hashable | None = None, 
        num_candidates: int | None = None, 
        group2remaining_candidate_ids: List[Set[int]] | None = None,
        n_groups: int = 1,
        verbose_level: int = 0,
        ) -> None:
        """
        GraphExplorerの初期化
        
        Args:
            start_node: 開始ノード
            num_candidates: 各ノードの候補数
            group2remaining_candidate_ids: グループ別の候補IDセット
            n_groups: グループの数
            verbose_level: ログの詳細レベル
        """
        self._verbose_level = verbose_level
        self._n_groups = max(1, n_groups)

        self.reset()

    def reset(self) -> None:
        """探索状態をリセット"""
        # ノード情報の辞書
        self._nodes: Dict[Hashable, NodeInfo] = {}
        # グラフ: ノード -> {(エッジインデックス, ターゲットノード)}
        self._G: Dict[Hashable, Set[Tuple[int, Hashable]]] = defaultdict(set)
        # 逆グラフ: ノード -> {(エッジインデックス, ソースノード)}
        self._G_rev: Dict[Hashable, Set[Tuple[int, Hashable]]] = defaultdict(set)
        # フロンティア（テスト可能なノード）
        self._frontier: Set[Hashable] = set()
        # ノードごとの距離（フロンティアまで）
        self._dist: Dict[Hashable, int] = {}
        # 次のホップ情報
        self._next: Dict[Hashable, Tuple[int, Hashable]] = {}
        # 現在の優先度グループ
        self._active_group: int = 0

        # 疑わしい遷移を記録（重複テスト検出用）
        self.suspicious_transitions: Dict[Tuple[Hashable, int, Hashable], int] = {}
        self.suspicious_transitions_threshold: int = 3

        self._empty = True
    
    def initialize(self, start_node: Hashable | None = None, num_candidates: int | None = None, group2remaining_candidate_ids: List[Set[int]] | None = None) -> None:
        """
        グラフの初期化
        
        Args:
            start_node: 開始ノード
            num_candidates: 各ノードの候補数
            group2remaining_candidate_ids: グループ別の候補IDセット
        """
        if start_node is not None:
            self._add_new_node(start_node, num_candidates, group2remaining_candidate_ids=group2remaining_candidate_ids)

        if self._verbose_level >= 1:
            print(f"\nGraph is initialized with node: {self._nodes[start_node]}")
            self.dump()

    def record_test(
        self,
        node: Hashable,
        edge_idx: Hashable,
        success: bool,
        target_node: Optional[Hashable] = None,
        target_num_candidates: Optional[int] = None,
        group2remaining_candidate_ids: Optional[List[Set[int]]] = None,
        suspicious_transition: bool = False,
    ) -> None:
        """
        テスト結果を記録する
        
        Args:
            node: テストを実行したノード
            edge_idx: エッジのインデックス
            success: テストの成功状態
            target_node: 成功時のターゲットノード
            target_num_candidates: ターゲットノードの候補数
            group2remaining_candidate_ids: グループ別の候補IDセット
            suspicious_transition: 疑わしい遷移かどうか
        """
        if node not in self._nodes:
            raise KeyError(f"unknown node {node!r}") # TODO: あるいはそれをグラフに追加する
        node_info = self._nodes[node]

        # ノードが閉じられている場合の処理
        if node_info.closed:
            if target_node == self._nodes[node].edge_data["target"][edge_idx]:
                if self._verbose_level >= 1:
                    print(f"Node {node!r} is closed, skipping test {edge_idx!r}")
                return
            else:
                if self._verbose_level >= 1:
                    print(f"Node {node!r} is closed, we perform the test only if the target node is closer to frontier than the original target node. It will allow to fix the broken transition.")
                dist_to_frontier = self._dist.get(target_node, 0)
                prev_target_node = self._nodes[node].edge_data["target"][edge_idx]
                prev_dist_to_frontier = self._dist.get(prev_target_node, INFINITY)

                if dist_to_frontier < prev_dist_to_frontier:
                    if self._verbose_level >= 1:
                        print(f"Target node {target_node!r} is closer to frontier than the original target node {prev_target_node!r}, we perform the test")
                else:
                    if self._verbose_level >= 1:
                        print(f"Target node {target_node!r} is further from frontier than the original target node {prev_target_node!r}, we skip the test")
                    return

        # メタデータを直ちに保存
        if self._verbose_level >= 1:
            print(f"Recording action {edge_idx} from {node} to {target_node} with success {success}")

        # 疑わしい遷移の処理
        if suspicious_transition:
            self.suspicious_transitions[(node, edge_idx, target_node)] = self.suspicious_transitions.get((node, edge_idx, target_node), 0) + 1
            print(f"Suspicious transition detected: {node, edge_idx, target_node}, count: {self.suspicious_transitions[(node, edge_idx, target_node)]}")

            if self.suspicious_transitions[(node, edge_idx, target_node)] < self.suspicious_transitions_threshold:
                print(f"It will be ignored for now, but will be allowed after {self.suspicious_transitions_threshold} attempts")
                return
            else:
                print(f"Transition is recorded as permanent")
        
        # テスト結果をノードに記録
        node_info.record_test(edge_idx, success, target_node)
        
        # 成功したホップ ⇒ エッジを登録し、おそらく新しいノードを発見
        if success == 1:
            if target_node is None:
                raise ValueError("target_node required when success=True")

            # 新しいノードかどうかをチェック
            if target_node not in self._nodes:
                new_node = True
                if target_num_candidates is None:
                    raise ValueError("target_num_candidates required for a new node")
                self._add_new_node(target_node, target_num_candidates, group2remaining_candidate_ids=group2remaining_candidate_ids)
            else:
                new_node = False

            # グラフにエッジを追加
            self._G[node].add((edge_idx, target_node))
            self._G_rev[target_node].add((edge_idx, node))

            # ノードをクローズするか判定
            if not self._nodes[node].has_open_group(self.active_group):
                self._close_node(node)

            # ターゲットノードの状態を更新
            if self._nodes[target_node].has_open_group(self.active_group):
                self._rebuild_distances()
            else:
                self._close_node(target_node)
                self._maybe_advance_group(target_node)

        else:
            # テスト失敗時
            if not self._nodes[node].has_open_group(self.active_group):
                self._close_node(node)
                self._maybe_advance_group(node)

        # ログ出力
        if self._verbose_level >= 1:
            if success == 1:
                success_str = "succeeded"
            elif success == -1:
                success_str = "threw an error"
            else:
                success_str = "failed"

            print(f"\n\nNode {node!r} candidate {edge_idx!r} {success_str}:")
            print(f"Source node:\n{self._nodes[node]}")
            if success == 1:
                print(f"{'NEW' if new_node else 'Existing'} target node:\n{self._nodes[target_node]}")
        self.dump()

    def get_distance(self, node: Hashable) -> Optional[int]:
        """
        ノードからフロンティアまでの距離を取得
        
        Returns:
            距離、または到達不可能な場合はNone
        """
        d = self._dist.get(node)
        return None if d is None or d == float("inf") else d

    def get_next_hop(self, node: Hashable) -> Optional[Hashable]:
        """
        ノードからフロンティアへの次のホップを取得
        
        注: 非推奨
        
        Returns:
            次のホップノード
        """
        if node in self._frontier:
            return node
        nxt = self._next.get(node)
        if nxt is None:
            return None
        # _nextは(edge_idx, next_node)を保存する可能性がある; ノードのみを返す
        if isinstance(nxt, tuple) and len(nxt) == 2:
            return nxt[1]
        return nxt

    def edge_info(self, node: Hashable, edge_idx: Hashable) -> np.ndarray:
        """ノードのエッジ情報を取得"""
        return self._nodes[node].edge_data[edge_idx]

    def is_finished(self) -> bool:
        """探索が完了したかどうかをチェック（フロンティアが空かどうか）"""
        return not self._frontier

    @property
    def active_group(self) -> int:
        """現在のアクティブなグループIDを取得"""
        return self._active_group
    
    @property
    def empty(self) -> bool:
        """グラフが空かどうかをチェック"""
        return self._empty

    def _add_new_node(self, node: Hashable, 
        n_candidates: int, 
        group2remaining_candidate_ids: Optional[List[Set[int]]] = None
        ) -> None:
        """
        新しいノードをグラフに追加
        
        Args:
            node: ノードの識別名
            n_candidates: 候補の数
            group2remaining_candidate_ids: グループ別の候補IDセット
        """
        if n_candidates < 1:
            raise ValueError("num_candidates must be positive")

        # ノード情報を作成して登録
        self._nodes[node] = NodeInfo(node, n_candidates, self._n_groups, group2remaining_candidate_ids=group2remaining_candidate_ids)
        self._G[node] = set()
        self._G_rev[node] = set()

        if self._empty:
            self._empty = False

        # アクティブグループに未テストのエッジがあればフロンティアに追加
        if self._nodes[node].has_open_group(self.active_group):
            self._frontier.add(node)
        else:
            self._close_node(node)
            self._maybe_advance_group(node)


    def _close_node(self, node: Hashable) -> None:
        """
        ノードをクローズする（すべての候補がテスト済み）
        
        Args:
            node: クローズするノード
        """
        node_info = self._nodes[node]
        if node_info.closed:
            return
        node_info.closed = True
        self._frontier.discard(node)
        # フロンティアからの削除は、グラフ内のいくつかの距離を増加させる可能性がある
        self._rebuild_distances()

    def _tighten_from_new_source(self, src: Hashable) -> None:
        """
        新しいソースノードから距離を短縮
        
        注: もう使われていない
        """
        dq = deque([src])
        self._dist[src] = 0
        self._nodes[src].distance = 0
        while dq:
            v = dq.popleft()
            v_dist = self._dist.get(v, INFINITY)
            for edge_idx, u in self._G_rev.get(v, ()):  # (edge_idx, source_node)
                initial_u_dist = self._dist.get(u, INFINITY)
                u_edge_data = self._nodes[u].edge_data
                u_edge_data["distance"][edge_idx] = self._nodes[v].distance + 1
                updated_u_dist = u_edge_data["distance"][u_edge_data["group"] <= self.active_group].min()
                self._nodes[u].distance = updated_u_dist
                self._dist[u] = updated_u_dist
                if updated_u_dist > initial_u_dist:
                    dq.append(u)

    def _rebuild_distances(self) -> None:
        """
        グラフのフロンティアノードから距離を再構築する
        BFS（幅優先探索）を使用して各ノードまでの最短距離を計算
        """
        self._dist.clear()
        self._next.clear()
        dq = deque(self._frontier)
        
        # すべてのノードの距離を初期化
        for node, node_info in self._nodes.items():
            node_info.distance = INFINITY
            self._dist[node] = INFINITY
        
        # フロンティアノードの距離を0に設定
        for src in self._frontier:
            self._nodes[src].distance = 0
            self._dist[src] = 0
        
        # BFSで距離を計算
        while dq:
            v = dq.popleft()
            v_dist = self._dist.get(v, INFINITY)
            # 逆グラフから来元のノードを取得
            for edge_idx, u in self._G_rev.get(v, ()):  # (edge_idx, source_node)
                u_info = self._nodes[u]
                u_dist = self._dist.get(u, INFINITY)
                # エッジの距離を更新
                u_info.edge_data["distance"][edge_idx] = v_dist + 1
                # より短い距離が見つかったら更新
                if u_dist > u_info.edge_data["distance"][edge_idx]:
                    u_info.distance = u_info.edge_data["distance"][edge_idx]
                    self._dist[u] = u_info.edge_data["distance"][edge_idx]
                    self._next[u] = (edge_idx, v)
                    dq.append(u)

    def _maybe_advance_group(self, current_node: Hashable) -> None:
        """
        現在のアクティブグループが与えられた場合、
        現在のノードからフロンティアノードに到達できない場合は、
        次の高いグループIDに進め、距離を再構築する
        
        Args:
            current_node: チェック対象のノード
        """
        distance = self._nodes[current_node].distance
        while distance == INFINITY and self.active_group < self._n_groups - 1:
            print(f"Node {current_node!r} is not reachable from any frontier node under {self.active_group}, advancing to the next group")

            self._active_group += 1
            self._dist.clear()
            self._next.clear()
            self._frontier.clear()

            # すべてのノードのアクティブグループを更新
            for node, node_info in self._nodes.items():
                node_info.active_group = self.active_group
                if node_info.has_open_group(self.active_group):
                    self._frontier.add(node)
                    node_info.closed = False

            # 距離を再構築
            self._rebuild_distances()
            distance = self._dist.get(current_node)
        
    def dump(self) -> None:
        """探索の状態を出力（デバッグ用）"""
        if self._verbose_level >= 1:
            print("=== explorer state ===")
            print("frontier :", self._frontier)
            print("N nodes  :", len(self._nodes))
            print("N edged candidates  :", sum(len(node_info.edge_data) for node_info in self._nodes.values()))
            if self._verbose_level >= 2:
                print("Graph    :", self._G)
                print("dist     :", self._dist)
                print("next hop :", self._next)
            print("======================")

    def print_all_nodes(self) -> None:
        """すべてのノードの情報を出力"""
        for node_info in self._nodes.values():
            print(node_info)

    def choose_edge(self, node: Hashable, return_reasoning: bool = False) -> Hashable:
        """
        ノードから選ぶべきエッジを選択
        
        Args:
            node: ノード
            return_reasoning: 理由も返すかどうか
            
        Returns:
            選択されたエッジのインデックス（オプションで理由も返す）
        """
        # TODO: 完全にランダムなエッジを選択できるようにする
        node_info = self._nodes[node]
        if node_info.has_open_group(self.active_group):
            # アクティブグループ以下の未テストエッジを収集
            untested_edges = []
            for group_id in range(self.active_group + 1):
                untested_edges.extend(node_info.group2remaining_candidate_ids[group_id])
            if not untested_edges:
                raise ValueError("No untested edges in the current group while the group is open")

            # ランダムにエッジを選択
            edge_idx = random.choice(untested_edges)
            reasoning = f"Randomly chose untested edge {edge_idx} from group {self.active_group} with {node_info.group2remaining_candidate_ids} group2candidates\n"
        else:
            # 最短距離のエッジを選択
            lowest_dist = node_info.distance
            print(f"Lowest dist: {lowest_dist}")
            edges_with_lowest_dist = [edge_idx for edge_idx, edge_data in enumerate(node_info.edge_data) if edge_data["distance"] <= lowest_dist and edge_data["result"] == 1 and edge_data["group"] <= self.active_group]
            edge_idx = random.choice(edges_with_lowest_dist)
            reasoning = f"Chose edge {edge_idx} with lowest dist {lowest_dist}\n"

        reasoning += f"Node info: {node_info}\n"
        

        if return_reasoning:
            return edge_idx, reasoning
        else:
            return edge_idx



def _generate_random_grid(rows: int, cols: int, density: float = 0.7, seed: int | None = None) -> np.ndarray:
    """
    ランダムなグリッドを生成
    
    Args:
        rows: グリッドの行数
        cols: グリッドの列数
        density: ノードが存在する確率
        seed: RNGのシード
        
    Returns:
        ブール値の配列（Trueはノード、Falseは壁）
    """
    rng = np.random.default_rng(seed)
    grid = rng.random((rows, cols)) < density

    # セキュリティ: 少なくとも1つのノードが存在することを確認して、有効な開始を保証
    if not grid.any():
        # 中央のセルを通路可能に強制
        grid[rows // 2, cols // 2] = True

    return grid


# 方向ベクトル、インデックス0-3  (上、右、下、左)
_DIRS = {
    0: (-1, 0),  # 上
    1: (0, 1),   # 右
    2: (1, 0),   # 下
    3: (0, -1),  # 左
}


def _visualize_grid(grid: np.ndarray, explorer: "GraphExplorer", start_node: tuple[int, int]) -> None:
    """
    グリッドの状態を文字で表示
    
    凡例:
        "#"  壁/空きセル
        "?"  通路可能だが未発見のセル
        "o"  発見され、閉じられたノード（すべてのエッジがテスト済み）
        "F"  フロンティアノード（未テストの候補がまだある）
        "S"  開始ノード
    """
    rows, cols = grid.shape
    lines: list[str] = []
    for r in range(rows):
        row_chars: list[str] = []
        for c in range(cols):
            cell = (r, c)
            if not grid[r, c]:
                row_chars.append("#")
                continue

            if cell == start_node:
                row_chars.append("S")
            elif cell in explorer._frontier:
                row_chars.append("F")
            elif cell in explorer._nodes:
                row_chars.append("o")
            else:
                row_chars.append("?")
        lines.append(" ".join(row_chars))

    print("\nCurrent explorer view:")
    print("\n".join(lines))
    print()

def _plot_grid(
    grid: np.ndarray,
    explorer: "GraphExplorer",
    start_node: tuple[int, int],
    last_node: tuple[int, int] | None = None,
    last_edge: tuple[tuple[int, int], int] | None = None,
    log_text: str | None = None,
    *,
    figsize: tuple[int, int] | None = None,
    frames: list[np.ndarray] | None = None,
    group_colors: dict[int, str] | None = None,
    n_groups: int = 1,
) -> None:
    """
    matplotlibでグリッドを可視化
    
    - 壁: 黒
    - 未発見のノード: 灰色
    - 発見されたノード: 白
    - フロンティアノード: 緑
    - 最後のノード: 青
    - 開始ノード: 金色
    
    矢印:
        - 成功（エッジが存在） - 緑色
        - 失敗したプローブ - 赤色
        - 未テストの候補 - 灰色（薄い）
    """
    # グループ色の設定
    if n_groups > 1 and group_colors is None:
        default_palette = plt.get_cmap("tab10")
        group_colors = {grp: default_palette(grp % 10) for grp in range(n_groups)}

    rows, cols = grid.shape

    # 図のサイズを設定
    if figsize is None:
        figsize = (max(4, cols), max(4, rows))

    plt.clf()
    fig = plt.gcf()
    fig.set_size_inches(*figsize)
    ax = fig.gca()

    ax.set_aspect("equal")
    # グリッド線を設定
    ax.set_xticks(np.arange(-0.5, cols, 1))
    ax.set_yticks(np.arange(-0.5, rows, 1))
    ax.grid(True, which="both", color="lightgrey", linewidth=0.5)
    ax.set_xticklabels([])
    ax.set_yticklabels([])

    # グリッドセルを描画
    for r in range(rows):
        for c in range(cols):
            facecolor = "black"  # 壁のデフォルト
            if grid[r, c]:
                cell = (r, c)
                if cell == last_node:
                    facecolor = "blue"
                elif cell in explorer._frontier:
                    facecolor = "green"
                elif cell in explorer._nodes:
                    facecolor = "white"
                else:
                    facecolor = "grey"

            rect = Rectangle(
                (c - 0.5, r - 0.5),
                1,
                1,
                facecolor=facecolor,
                edgecolor="lightgrey",
                linewidth=0.5,
                alpha=0.6,
                zorder=0,
            )
            ax.add_patch(rect)

    # 開始マーカーを描画
    ax.plot(start_node[1], start_node[0], marker="*", color="gold", markersize=12, zorder=4)

    # 探索されたノードの矢印を描画
    for (r, c), info in explorer._nodes.items():
        for edge_idx in range(4):
            dr, dc = _DIRS[edge_idx]
            dx, dy = dc, dr

            # 矢印の長さと色を決定
            length_scale = 0.4
            succ_flag = False

            res = info.edge_data["result"][edge_idx] if edge_idx < len(info.edge_data) else 0
            if res != 0:
                succ_flag = (res == 1)

                # 最後にテストされたエッジを黒でハイライト
                if last_edge is not None and last_edge == ((r, c), edge_idx):
                    color = "black"
                    alpha = 1.0
                    lw = 2.5
                else:
                    color = "green" if succ_flag else "red"
                    alpha = 0.9
                    lw = 1.8
            else:
                group_id = int(info.edge_data["group"][edge_idx]) if edge_idx < len(info.edge_data) else 0
                color = group_colors.get(group_id, "grey") if group_colors else "grey"
                alpha = 0.8
                lw = 1.2

            # 矢印を描画
            arr = ax.arrow(
                c,
                r,
                dx * length_scale,
                dy * length_scale,
                head_width=0.15,
                head_length=0.15,
                fc=color,
                ec=color,
                alpha=alpha,
                linewidth=lw,
                length_includes_head=True,
                zorder=1,
            )

            # 成功したエッジに距離情報を注釈
            if succ_flag:
                target = None
                for e_idx, tgt in explorer._G.get((r, c), set()):
                    if e_idx == edge_idx:
                        target = tgt
                        break
                if target is not None:
                    dist_val = explorer.get_distance(target)
                    dist_val_txt = "∞" if dist_val is None else str(dist_val)

                    text_x = c + dx * length_scale * 0.5
                    text_y = r + dy * length_scale * 0.5
                    ax.text(text_x, text_y, dist_val_txt, color="black", fontsize=8, ha="center", va="center", zorder=4)

    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.invert_yaxis()
    plt.tight_layout()

    # ログテキストをオーバーレイ
    if log_text is not None:
        fig.text(0.02, 0.98, log_text, fontsize=9, va='top', ha='left', bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    # 凡例要素を作成
    legend_elements = [
        Patch(facecolor="black", edgecolor="lightgrey", label="Wall"),
        Patch(facecolor="grey", edgecolor="lightgrey", label="Unknown node"),
        Patch(facecolor="white", edgecolor="lightgrey", label="Discovered node"),
        Patch(facecolor="green", edgecolor="lightgrey", label="Frontier node"),
        Patch(facecolor="blue", edgecolor="lightgrey", label="Current node"),
        Patch(facecolor="gold", edgecolor="lightgrey", label="Start node"),
        Line2D([0], [0], color="black", lw=2, label="Last tested edge"),
        Line2D([0], [0], color="green", lw=2, label="Successful edge"),
        Line2D([0], [0], color="red", lw=2, label="Failed edge"),
        Line2D([0], [0], color="grey", lw=2, label="Untested candidate"),
    ]

    # 候補グループの色を凡例に追加
    if n_groups > 1:
        for gid in range(n_groups):
            col = group_colors.get(gid, plt.get_cmap("tab10")(gid % 10)) if group_colors else plt.get_cmap("tab10")(gid % 10)
            legend_elements.append(Line2D([0], [0], color=col, lw=2, label=f"Candidate group {gid}"))

    # 凡例の表示空間を確保
    plt.subplots_adjust(right=0.65)

    # 凡例を配置
    legend_obj = fig.legend(
        handles=legend_elements,
        loc="center left",
        bbox_to_anchor=(0.68, 0.5),
        bbox_transform=fig.transFigure,
        fontsize=7,
        framealpha=0.9,
    )

    legend_obj.set_zorder(10)

    plt.draw()
    plt.pause(0.001)

    # GIF用にフレームをキャプチャ
    if frames is not None:
        canvas = fig.canvas
        canvas.draw()
        w, h = canvas.get_width_height()
        if hasattr(canvas, "tostring_rgb"):
            buf = canvas.tostring_rgb()
            channels = 3
        elif hasattr(canvas, "tostring_argb"):
            buf = canvas.tostring_argb()
            channels = 4
        else:
            raise RuntimeError("Canvas does not support RGB extraction")

        total_px = len(buf) // channels
        scale = int(round((total_px / (w * h)) ** 0.5))
        w_scaled, h_scaled = w * scale, h * scale

        img = np.frombuffer(buf, dtype=np.uint8).reshape(h_scaled, w_scaled, channels)
        if channels == 4:
            img = img[:, :, [1, 2, 3]]
        frames.append(img.copy())


def run_grid_demo(
    rows: int = 6,
    cols: int = 6,
    density: float = 0.7,
    seed: int | None = None,
    step_sleep: float | None = None,
    n_groups: int = 1,
    group_colors: dict[int, str] | None = None,
    plot: bool = True,
    save_gif: bool = True,
    gif_path: str = "exploration.gif",
    error_chance: float = 0.3,
) -> None:
    """
    グリッドワールド上で探索のデモンストレーション
    
    Args:
        rows: グリッドの行数
        cols: グリッドの列数
        density: ノードが存在する確率
        seed: RNGのシード
        step_sleep: ステップ間の遅延（秒）
        n_groups: グループの数
        group_colors: グループごとの色
        plot: 可視化するかどうか
        save_gif: GIFを保存するかどうか
        gif_path: GIFの保存先パス
        error_chance: エラーが発生する確率
    """
    import time

    # ランダムなグリッドを生成
    grid = _generate_random_grid(rows, cols, density, seed)

    # ランダムな開始ノードを選択
    node_coords = list(zip(*np.where(grid)))
    start_node = random.choice(node_coords)

    # 各候補をグループに割り当て
    candidate2group = {i: random.randint(0, n_groups-1) for i in range(4)}

    print(f"Starting exploration at {start_node} on a {rows}x{cols} grid (density={density:.2f})\n")

    # GraphExplorerを初期化
    gx = GraphExplorer(n_groups=n_groups, verbose_level=2)
    print(f"candidate2group: {candidate2group}\n")
    gx.initialize(start_node=start_node, num_candidates=4, group2remaining_candidate_ids=[{i for i, g in candidate2group.items() if g == gid} for gid in range(n_groups)])

    # フレームバッファ
    frames: list[np.ndarray] = [] if plot and save_gif else []

    if plot:
        plt.ion()

    step_counter = 0
    _visualize_grid(grid, gx, start_node)
    if plot:
        _plot_grid(grid, gx, start_node, last_node=start_node, last_edge=None, log_text=f"Group NA | Moved to {start_node}", frames=frames if save_gif else None, n_groups=n_groups, group_colors=group_colors)
        gx.dump()

    current_node = start_node
    # メイン探索ループ
    while not gx.is_finished():
        node_info = gx._nodes[current_node]

        # 現在のノードが枯渇している場合、フロンティアに向かって移動
        if not node_info.has_open_group(gx.active_group):
            next_hop = gx.get_next_hop(current_node)
            if next_hop is None:
                print(f"Node {current_node} is exhausted and no path to frontier. Finishing.")
                break

            # 自己ループチェック
            if next_hop == current_node:
                gx._close_node(current_node)
                gx._maybe_advance_group(current_node)
                next_hop = gx.get_next_hop(current_node)
                if next_hop is None or next_hop == current_node:
                    print(f"Node {current_node} is exhausted and stuck. Finishing.")
                    break

            print(f"Node {current_node} exhausted. Traveling to {next_hop} towards nearest frontier.")
            step_counter += 1
            current_node = next_hop

            # ノードがまだ開いていない場合は、グループを進める
            if not gx._nodes[current_node].has_open_group(gx.active_group):
                gx._maybe_advance_group(current_node)

            _visualize_grid(grid, gx, start_node)
            if plot:
                _plot_grid(
                    grid, gx, start_node,
                    last_node=current_node,
                    last_edge=None,
                    log_text=f"Group {gx.active_group} | travel",  
                    frames=frames if save_gif else None,
                    n_groups=n_groups, group_colors=group_colors,
                )
                gx.dump()
                gx.print_all_nodes()
            if step_sleep is not None:
                time.sleep(step_sleep)
                continue

        # 開いているエッジを持つノードでテストを実行
        group_id = gx.active_group
        prioritized_edges = []
        for gid in range(0, group_id + 1):
            prioritized_edges.extend(list(node_info.group2remaining_candidate_ids[gid]))

        moved = False
        for edge_idx in prioritized_edges:
            step_counter += 1

            # ターゲットセルを計算
            dr, dc = _DIRS[edge_idx]
            neigh = (current_node[0] + dr, current_node[1] + dc)

            # テストが成功したかどうかを判定
            is_success = 0 <= neigh[0] < rows and 0 <= neigh[1] < cols and grid[neigh]

            # ランダムなエラーをシミュレート
            if error_chance > random.random():
                result_code = -1
            else:
                result_code = 1 if is_success else 0

            # テスト結果を記録
            outcome_str = "fail"
            if result_code == 1:
                outcome_str = "success"
                target_group2remaining_candidate_ids = [set() for _ in range(n_groups)]
                for i in range(4):
                    gid = random.randint(0, n_groups - 1)
                    target_group2remaining_candidate_ids[gid].add(i)
                gx.record_test(current_node, edge_idx, 1, neigh, 4, group2remaining_candidate_ids=target_group2remaining_candidate_ids)
            elif result_code == 0:
                gx.record_test(current_node, edge_idx, 0)
            else:  # result_code == -1
                outcome_str = "error"
                gx.record_test(current_node, edge_idx, -1)

            print(f"Step {step_counter}: at {current_node} tested edge {edge_idx} → {outcome_str}")

            edge_group_id = int(node_info.edge_data["group"][edge_idx]) if edge_idx < len(node_info.edge_data) else 0
            cur_dist = gx.get_distance(current_node)
            dist_txt = "∞" if cur_dist is None else str(cur_dist)
            log_line = (
                f"group={gx.active_group} node={current_node} (dist {dist_txt}) | "
                f"edge {edge_idx} (grp {edge_group_id}) → {outcome_str}"
            )
            _visualize_grid(grid, gx, start_node)
            if plot:
                _plot_grid(
                    grid, gx, start_node,
                    last_node=current_node,
                    last_edge=((current_node), edge_idx),
                    log_text=log_line,
                    frames=frames if save_gif else None,
                    n_groups=n_groups, group_colors=group_colors,
                )
                gx.dump()
                gx.print_all_nodes()
            if step_sleep is not None:
                time.sleep(step_sleep)

            # ノードの位置を更新
            if result_code == 1:
                current_node = neigh
                moved = True
                break
            elif result_code == -1:
                print(f"Probe error at {current_node}! Returning to start node {start_node}.")
                current_node = start_node
                moved = True
                break

        if not moved:
            # すべてのエッジが失敗したので、次のループで移動ロジックが実行される
            pass

    print("Exploration finished – every node is closed and no frontier remains.")
    if plot:
        # 最終フレームを描画
        _plot_grid(
            grid,
            gx,
            start_node,
            last_node=None,
            frames=frames if save_gif else None,
            n_groups=n_groups,
            group_colors=group_colors,
        )

        plt.ioff()

        # GIFを保存
        if save_gif and frames:
            print(f"Saving cropped GIF with {len(frames)} frames to {gif_path} …")

            from PIL import Image, ImageChops

            pil_frames = [Image.fromarray(frame) for frame in frames]

            # 非白領域の境界ボックスを計算
            bbox_union = None
            white_bg = Image.new("RGB", pil_frames[0].size, (255, 255, 255))
            for im in pil_frames:
                diff = ImageChops.difference(im, white_bg)
                bbox = diff.getbbox()
                if bbox is None:
                    continue
                if bbox_union is None:
                    bbox_union = bbox
                else:
                    l1, t1, r1, b1 = bbox_union
                    l2, t2, r2, b2 = bbox
                    bbox_union = (min(l1, l2), min(t1, t2), max(r1, r2), max(b1, b2))

            if bbox_union is None:
                bbox_union = (0, 0) + pil_frames[0].size

            # フレームをトリミング
            cropped_frames = [im.crop(bbox_union) for im in pil_frames]

            # GIFとして保存
            cropped_frames[0].save(
                gif_path,
                save_all=True,
                append_images=cropped_frames[1:],
                duration=500,
                loop=0,
            )

        plt.show()


if __name__ == "__main__":

    print("\n========== SIMPLE TEST ==========")
    gx = GraphExplorer(verbose_level=2)
        
    # ノードAを2つの候補で初期化
    gx.initialize("A", 2)

    # エラーをシミュレート（3回エラーで失敗扱い）
    gx.record_test("A", 0, -1)
    gx.record_test("A", 0, -1)
    gx.record_test("A", 0, -1)

    # 候補1をテスト（成功 → ノードBを発見）
    gx.record_test("A", 1, True, "B", 3)  # Aは自動的にクローズ

    # ノードBをテスト
    gx.record_test("B", 0, False)
    gx.record_test("B", 1, True,  "C", 1)  # Cを発見
    gx.record_test("B", 2, False)  # Bはクローズ

    # ノードCをテスト
    gx.record_test("C", 0, True, "D", 4)

    gx.print_all_nodes()


    print("\n========== TEST WITH GROUPS ==========")
    # 3つのグループで初期化
    gx = GraphExplorer(n_groups=3, verbose_level=2)
    gx.initialize("A", 4, group2remaining_candidate_ids=[[0, 1], [2], [3]])

    # テスト実行
    gx.record_test("A", 0, False)
    gx.record_test("A", 1, False)

    gx.record_test("A", 2, True, "B", 3, group2remaining_candidate_ids=[[0], [2], [1]])

    gx.record_test("B", 0, True, "A")

    gx.record_test("A", 2, True, "B")

    gx.record_test("B", 2, False)

    gx.print_all_nodes()


    print("\n========== GRID WORLD DEMO ==========")
    # グリッドワールドのデモを実行
    group_colors = {0: "purple", 1: "orange", 2: "grey"}
    run_grid_demo(rows=6, cols=6, density=0.7, seed=12345, step_sleep=None, plot=True, save_gif=True, gif_path="grid_exploration.gif", n_groups=3, group_colors=group_colors, error_chance=0.1)
