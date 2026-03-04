import os
import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt
import joblib
from mplsoccer import Pitch

import datatools.representation.versa.config as config

field_length: int = int(config.field_length)  # unit: meters
field_width: int = int(config.field_width)

class HeatmapGenerator:
    def __init__(self, save_path, bins=(25, 25), include_event_types: list = []):
        self.save_path = save_path
        self.include_event_types = include_event_types
        self.pitch = Pitch(pitch_type="custom", pitch_length=field_length, pitch_width=field_width,
                        line_zorder=2, pitch_color="#22312b", line_color="#efefef")
        self.heatmap = {}
        self.bins = bins

    def generate_prob_maps(self, game_id, df, sigma=1):
        folder_path = os.path.join(self.save_path, str(game_id))
        os.makedirs(folder_path, exist_ok=True)

        prob_maps = {}
        teams = df["team_id"].unique()

        for team_id in teams:
            prob_maps[team_id] = {}
            self.heatmap[team_id] = {}

            team_df = df[df["team_id"] == team_id]
            player_ids = team_df["player_id"].unique()

            for id in player_ids:
                player_df = team_df[team_df["player_id"] == id]
                player_df = player_df[player_df["type_name"].isin(self.include_event_types)]

                if "reactor_player_id" in team_df.columns:
                    reactor_player_df = team_df[team_df["reactor_player_id"] == id]
                    player_df = pd.concat([player_df, reactor_player_df])

                bin_statistic = self.pitch.bin_statistic(player_df["start_x"].values, player_df["start_y"].values, 
                                    statistic="count", bins=self.bins, normalize=True)    
                if player_df.empty:
                    continue
                bin_statistic["statistic"] = gaussian_filter(bin_statistic["statistic"], sigma=sigma) 

                # TODO: paramter = bin, sigma에 따른 확률값 변화: 변화에 따른 확률값이 매우 달라지므로 적절한 파라미터로 설정
                # non_zero_indices = np.nonzero(bin_statistic["statistic"])
                # non_zero_values = bin_statistic["statistic"][non_zero_indices]
                # print(f"Player {id} non-zero values: {non_zero_values}")
              
                prob_maps[team_id][id] = bin_statistic["statistic"] # after off-ball contribution
                self.heatmap[team_id][id] = bin_statistic # only for visualization
            
        file_path = os.path.join(folder_path, f"prob_map.pkl")
        joblib.dump(prob_maps, file_path)

        #self._save_heatmap(folder_path, game_id)

    def generate_prob_maps_by_time(self, game_id, df, sigma=1, time_window=10):
        prob_maps = {}
        df = df[df["player_id"].notna()].reset_index(drop=True)
        df["time_bin"] = (df["time_seconds"] // (time_window * 60)).astype(int)

        # team_id: Attacke vs Defense에 따라 contribution이 다름
        # (period, time_bin): Time Window 따라 contribution이 다름
        # player_id: 선수별로 contribution이 다름
        for team_id in df["team_id"].unique():
            prob_maps[team_id] = {}
            self.heatmap[team_id] = {}

            for period in df["period_id"].unique():
                period_df = df[(df["period_id"] == period)]

                time_bins = period_df["time_bin"].max() # unique함수를 사용하지 않은 이유: 팀 별 on-ball, off-ball이 없는 time window가 존재하는 경우에도 global feature를 생성하기 위함
                player_ids = period_df[period_df["team_id"] == team_id]["player_id"].unique() # team_id에 해당하는 선수들만 추출

                # generate heatmap for each player: if a player does not have any event in the Time Window, use global features
                for time_bin in range(time_bins+1):
                    prob_maps[team_id][(period, time_bin)] = {}
                    self.heatmap[team_id][(period, time_bin)] = {}

                    for id in player_ids:
                        # time_bin, include_event_types조건문을 위에 사전에 사용하지 않는 이유
                        # 팀 별 on-ball, off-ball이 존재하지 않는 time window, player_id가 있는 경우 예외처리를 위함. 위에서 사전에 사용하면 검출조차 못함
                        player_df = period_df[
                            (period_df["player_id"] == id) & 
                            (period_df["time_bin"] == time_bin) &
                            (period_df["type_name"].isin(self.include_event_types))
                        ]

                        if "reactor_player_id" in period_df.columns:
                            reactor_player_df = period_df[(period_df["reactor_player_id"] == id) & (period_df["time_bin"] == time_bin)]
                            player_df = pd.concat([player_df, reactor_player_df], axis=0) # maximum 2 rows, minimun 1 row
                        
                        # global features1: if a player does not have any event in the Time Window, use a first event after time bin and a last event before time bin
                        if player_df.empty:
                            player_df1 = period_df[(period_df["player_id"] == id) & 
                                                   (period_df["time_bin"] > time_bin) &
                                                   (period_df["type_name"].isin(self.include_event_types))].head(1)
                            player_df2 = period_df[(period_df["player_id"] == id) & 
                                                   (period_df["time_bin"] < time_bin) &
                                                   (period_df["type_name"].isin(self.include_event_types))].tail(1) 
                            player_df = pd.concat([player_df1, player_df2], axis=0) # maximum 2 rows, minimun 1  row

                        # global features2: if a player does not have any event in the period, use a uniform distribution(p = 1 / (105 * 68) = 0.00014)
                        if player_df.empty:
                            prob = 1 / (self.bins[0] * self.bins[1])
                            prob_maps[team_id][(period, time_bin)][id] = np.full((self.bins[1], self.bins[0]), prob) # after off-ball contribution(only 2d matrix)
                        else:
                            bin_statistic = self.pitch.bin_statistic(player_df["start_x"].values, player_df["start_y"].values, 
                                                statistic="count", bins=self.bins, normalize=True)    

                            bin_statistic["statistic"] = gaussian_filter(bin_statistic["statistic"], sigma=sigma) 

                            prob_maps[int(team_id)][(period, time_bin)][id] = bin_statistic["statistic"] # 68 x 105: after off-ball contribution(only 2d matrix)
                            self.heatmap[int(team_id)][(period, time_bin)][id] = bin_statistic # Pitch Object

        return prob_maps

    def _save_heatmap(self, folder_path, game_id):
        for team_id, team_maps in self.heatmap.items():
            num_players = len(team_maps)
            cols = 5  # 한 행에 최대 5명
            rows = (num_players // cols) + (num_players % cols > 0)  # 필요한 행 수 계산

            fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3), constrained_layout=True)
            axes = axes.flatten()  # 1차원 배열로 변환
            fig.set_facecolor("#22312b")

            for idx, (player_id, prob_map) in enumerate(team_maps.items()):
                ax = axes[idx]

                pcm = self.pitch.heatmap(prob_map, ax=ax, cmap="hot", edgecolors="#22312b")

                cbar = fig.colorbar(pcm, ax=ax, shrink=0.6)
                cbar.outline.set_edgecolor("#efefef")
                cbar.ax.yaxis.set_tick_params(color="#efefef")
                plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#efefef")

                ax.set_title(f"Player {player_id}", color="#efefef", fontsize=10)
                ax.set_aspect("equal")  

            # 빈 서브플롯 제거
            for i in range(idx + 1, len(axes)):
                fig.delaxes(axes[i])

            # 이미지 저장
            image_path = os.path.join(folder_path, f"team_{team_id}_prob_map.png")
            plt.savefig(image_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
            plt.close()

    def play_left_to_right(self, df, home_team_id):
        # 원정 팀의 동작을 선택하여 좌표를 반전
        away_team = df["team_id"] != home_team_id

        for col in ["start_x", "end_x"]:
            df.loc[away_team, col] = field_length - df[away_team][col].values
        for col in ["start_y", "end_y"]:
            df.loc[away_team, col] = field_width - df[away_team][col].values

        for col in ["dx", "dy"]:
            df.loc[away_team, col] = -df[away_team][col].values

        return df