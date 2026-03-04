import os
import joblib
import json
import ast
import pandas as pd
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import CubicSpline
from scipy.spatial import distance
import matplotlib.pyplot as plt
from collections import defaultdict
from multiprocessing import Pool

import datatools.representation.versa.config as config
from env import PROJECT_DIR
player_path = os.path.join(PROJECT_DIR / "src" / "VERSA")

field_length: int = int(config.field_length)  # unit: meters
field_width: int = int(config.field_width)

class ProbabilityPointer:
    def __init__(self, game, prob_maps, player_time, radius=5, bins=(config.field_length, config.field_width)):
        self.home_team_id, self.away_team_id = game.home_team_id, game.away_team_id
        
        self.prob_maps = prob_maps 
        self.player_time = player_time
        
        self.x_bins, self.y_bins = bins
        self.radius = radius

        self.cached_cells = {}  # 특정 좌표 기준 반경 내 셀 캐싱
        self.cached_player_probabilities_static = {}  # 비실시간 캐시
        self.cached_player_probabilities_realtime = {}  # 실시간 캐시
        self.precomputed_cells = {}  # 반경 내 셀 미리 계산
    
        self._precompute_cells()

    def _get_cell_indexes(self, x, y):
        # 수정 사항: Pitch라이브러리르 통해 각 인덱스의 확률값을 계산할 때 y축 기준 flip된 확률분포라는 것을 주의!
        # x_bin = np.clip(x, 0, 25 - 1).astype(np.uint8)
        # y_bin = np.clip(25 - y, 0, 25 - 1).astype(np.uint8)
        x_bin = np.clip(x, 0, field_length - 1).astype(np.uint8)
        y_bin = np.clip(field_width - y, 0, field_width - 1).astype(np.uint8)
        return x_bin, y_bin
    
    def _precompute_cells(self):
        """
        반경 내 셀 좌표를 미리 계산하여 캐싱.
        """
        for x in range(self.x_bins):
            for y in range(self.y_bins):
                # _get_cell_indexes: 사용를 하지 않으면 히트맵을 105x68로 표현하지 않았을 때 적용이 불가능함
                self.precomputed_cells[(x, y, self.radius)] = [
                    (x + dx, y + dy)
                    for dx in range(-self.radius, self.radius + 1)
                    for dy in range(-self.radius, self.radius + 1)
                    if 0 <= x + dx < self.x_bins and 0 <= y + dy < self.y_bins
                    and np.sqrt(dx**2 + dy**2) <= self.radius
                ]

    def _get_cells_within_radius(self, x, y):
        """
        특정 좌표 (x, y) 기준으로 반경 내 셀 좌표를 반환.
        """
        x, y = self._get_cell_indexes(x, y)
        return self.precomputed_cells.get((x, y, self.radius), [])

    def _cache_player_probabilities(self, cache_type="static", players_to_update=None):
        """
        선수별 확률 캐시를 생성 또는 업데이트 (캐싱 타입에 따라 처리).
        - cache_type: "static" 또는 "realtime"
        - players_to_update: None이면 전체 선수, 리스트로 주어지면 해당 선수만 업데이트.
        """
        target_cache = (
            self.cached_player_probabilities_static if cache_type == "static" else self.cached_player_probabilities_realtime
        )

        for team_id, players in self.prob_maps.items():
            if team_id not in target_cache:
                target_cache[team_id] = {}

            for player_id, prob_map in players.items():
                if players_to_update and player_id not in players_to_update:
                    continue

                if player_id not in target_cache[team_id]:
                    target_cache[team_id][player_id] = np.zeros_like(prob_map)

                player_cache = np.zeros_like(prob_map)
                for x in range(prob_map.shape[0]):
                    for y in range(prob_map.shape[1]):
                        cells = self._get_cells_within_radius(x, y)
                        player_cache[x, y] = sum(prob_map[cell_x, cell_y] for cell_x, cell_y in cells)
                target_cache[team_id][player_id] = player_cache

    def _update_player_maps(self, player_positions, weight, kernel_sigma):
        """
        특정 선수들의 확률맵을 업데이트.
        """
        self.radius_limit = int(2 * kernel_sigma)
        players_to_update = set()

        for player_id, positions in player_positions.items():
            for team_id, players in self.prob_maps.items():
                if player_id in players:
                    prob_map = players[player_id]
                    for center_x, center_y in positions:
                        x_min, x_max = max(0, center_x - self.radius_limit), min(prob_map.shape[0], center_x + self.radius_limit + 1)
                        y_min, y_max = max(0, center_y - self.radius_limit), min(prob_map.shape[1], center_y + self.radius_limit + 1)

                        sub_map = prob_map[x_min:x_max, y_min:y_max].copy()

                        # 중심 좌표가 서브 맵 내에 있는지 확인
                        local_center_x, local_center_y = center_x - x_min, center_y - y_min
                        if 0 <= local_center_x < sub_map.shape[0] and 0 <= local_center_y < sub_map.shape[1]:
                            # 중심 좌표 업데이트
                            sub_map[local_center_x, local_center_y] += weight

                        prob_map[x_min:x_max, y_min:y_max] = gaussian_filter(sub_map, sigma=kernel_sigma)

                    prob_map /= np.sum(prob_map)  # 정규화
                    players_to_update.add(player_id)

        # 업데이트된 선수만 확률 캐시 재계산
        self._cache_player_probabilities(cache_type="realtime", players_to_update=players_to_update)

    def process_static(self, dataframe):
        """
        비실시간 데이터를 처리.
        """
        dataframe_prob = dataframe.copy()
        #self._cache_player_probabilities(cache_type="static")

        dataframe_prob['home_prob_static'] = [{} for _ in range(len(dataframe))]
        dataframe_prob['away_prob_static'] = [{} for _ in range(len(dataframe))]

        for idx, row in dataframe.iterrows():
            start_x, start_y = row['start_x'], row['start_y']

            # 1. 경로상애 위치한 선수에 contribution부여여
            # end_x, end_y = row['end_x'], row['end_y']

            # start_cell_x, start_cell_y = self._get_cell_indexes(start_x, start_y)
            # end_cell_x, end_cell_y = self._get_cell_indexes(end_x, end_y)

            # dataframe_prob.at[idx, 'home_prob_static'] = self._calculate_path_probabilities(
            #     self.home_team_id, start_cell_x, start_cell_y, end_cell_x, end_cell_y
            # )
            # dataframe_prob.at[idx, 'away_prob_static'] = self._calculate_path_probabilities(
            #     self.away_team_id, start_cell_x, start_cell_y, end_cell_x, end_cell_y
            # )

            # 2. 시작 위치에 있는 선수에 contribution 부여
            # center_x, center_y = self._get_cell_indexes(start_x, start_y)
            # dataframe_prob.at[idx, 'home_prob_static'] = self._calculate_team_probabilities(
            #     self.home_team_id, center_x, center_y, "static"
            # )
            # dataframe_prob.at[idx, 'away_prob_static'] = self._calculate_team_probabilities(
            #     self.away_team_id, center_x, center_y, "static"
            # )
            
            # 3. 시간대별 선수에 contribution 부여
            dataframe_prob.at[idx, 'home_prob_static'] = self._calculate_team_probabilities_by_time(
                self.home_team_id, row
            )
            dataframe_prob.at[idx, 'away_prob_static'] = self._calculate_team_probabilities_by_time(
                self.away_team_id, row
            )

        return dataframe_prob
    
    def _calculate_path_probabilities(self, team_id, start_x, start_y, end_x, end_y):
        cells = bresenham_line(start_x, start_y, end_x, end_y)

        team_probs = {}
        for player_id, prob_map in self.prob_maps[team_id].items():
            prob = sum(prob_map[x, y] for x, y in cells)
            team_probs[player_id] = prob
        return team_probs
    
    def _calculate_team_probabilities_by_time(self, team_id, row):
        key = (row.period_id, row.time_bin)
        start_x, start_y = row.start_x, row.start_y
        start_cell_x, start_cell_y = self._get_cell_indexes(start_x, start_y)

        def is_active_player(player_key):
            if player_key not in self.player_time:
                return False
            else:
                from_period, to_period = self.player_time[player_key]

            return from_period <= row.time_seconds <= to_period
        
        team_probs = {}
        try:
            for player_id, prob_map in self.prob_maps[team_id][key].items():
                player_key = f"{int(player_id)}_{int(row.period_id)}" # bepro key
                # row.time_seconds: 전후반 시작할 때 0s부터 시작
                #player_time: 전후반 각 선수의 출전 시간 구간. ex) p_1(전반)= [0, 2700] -> 0s ~ 45분, p_2(후반)= [0, 2700] -> 0s ~ 45분
                #if self.player_time[player_key][0] <= row.time_seconds <= self.player_time[player_key][1]: # 출전 시작 시간 <= event.time_seconds <= 출전 종료 시간
                if is_active_player(player_key):
                    prob = prob_map[start_cell_y, start_cell_x]
                    team_probs[player_id] = prob
                else:
                    continue # 선수가 출전하지 않은 시간대는 contribution을 부여하지 않음")
        except KeyError:
            print(f"KeyError: team_id={team_id}.")
            print(row)
            print(self.prob_maps.keys())
            print(self.prob_maps[team_id].keys())
            raise KeyError(f"KeyError: team_id={team_id}.")

        return team_probs
          
    def process_realtime(self, dataframe, weight=0.1, kernel_sigma=3, batch_size=100):
        """
        실시간 데이터를 처리.
        """
        dataframe_prob = dataframe.copy()
        self._cache_player_probabilities(cache_type="realtime")

        dataframe_prob['home_prob_realtime'] = [{} for _ in range(len(dataframe))]
        dataframe_prob['away_prob_realtime'] = [{} for _ in range(len(dataframe))]

        player_positions = defaultdict(list)

        for idx, row in dataframe.iterrows():
            start_x, start_y, player_id, team_id = row['start_x'], row['start_y'], row['player_id'], row['team_id']
            if pd.notna(start_x) and pd.notna(start_y):
                center_x, center_y = int(start_x), int(start_y)

                # 홈팀 확률 계산
                dataframe_prob.at[idx, 'home_prob_realtime'] = self._calculate_team_probabilities(
                    self.home_team_id, center_x, center_y, "realtime"
                )
                # 원정팀 확률 계산
                dataframe_prob.at[idx, 'away_prob_realtime'] = self._calculate_team_probabilities(
                    self.away_team_id, center_x, center_y, "realtime"
                )

                # 선수 위치 저장
                player_positions[player_id].append((center_x, center_y))

                # 배치 크기에 따라 업데이트 수행
                if (idx + 1) % batch_size == 0:
                    self._update_player_maps(player_positions, weight, kernel_sigma)
                    player_positions.clear()

        # 남은 이벤트 처리
        if player_positions:
            self._update_player_maps(player_positions, weight, kernel_sigma)

        return dataframe_prob

    def _calculate_team_probabilities(self, team_id, center_x, center_y, cache_type):
        """
        특정 팀의 선수별 확률 계산.
        """
        target_cache = (
            self.cached_player_probabilities_static if cache_type == "static" else self.cached_player_probabilities_realtime
        )

        team_probs = {}
        for player_id, prob_map in self.prob_maps[team_id].items():
            cached_prob_map = target_cache[team_id][player_id]
            prob = cached_prob_map[center_x, center_y]
            team_probs[player_id] = prob
        return team_probs

    def combined_match_probability(self, dataframe, weight=0.1, kernel_sigma=3):
        """
        비실시간과 실시간 데이터를 병렬로 처리 후 결과 병합.
        """
        with Pool(2) as pool:
            # 비실시간 데이터 처리 병렬 실행
            static_result = pool.apply_async(
                self.process_static, (dataframe)
            )

            # 실시간 데이터 처리 병렬 실행
            realtime_result = pool.apply_async(
                self.process_realtime, (dataframe, weight, kernel_sigma)
            )

            # 결과 가져오기
            static_result = static_result.get()
            static_result.reset_index(drop=True, inplace=True)
            realtime_result = realtime_result.get()
            realtime_result.reset_index(drop=True, inplace=True)

        # 결과 병합
        combined_result = pd.concat([static_result, realtime_result[['home_prob_realtime', 'away_prob_realtime']]], axis=1)
        return combined_result
    
    def normalize_probabilities(self, prob_dict):
        # 문자열인 경우 dictionary로 변환
        if isinstance(prob_dict, str):
            try:
                # 문자열을 Python dictionary로 변환
                prob_dict = ast.literal_eval(prob_dict)
            except (ValueError, SyntaxError):
                raise ValueError(f"Invalid dictionary format: {prob_dict}")
    
        # 정규화 로직
        total = sum(prob_dict.values())
        if total > 0:
            return {key: round(value / total, 3) for key, value in prob_dict.items()}
        return prob_dict  # total이 0인 경우 원래 값을 유지
    
def bresenham_line(x0, y0, x1, y1):
    """Bresenham's Line Algorithm to get the cells in a line between two points."""
    # 입력값을 내장 정수형으로 변환 (numpy scalar가 넘어올 경우 오버플로우를 방지)
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)

    cells = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        cells.append((x0, y0))

        if x0 == x1 and y0 == y1:
            break
        e2 = err * 2
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy

    return cells
