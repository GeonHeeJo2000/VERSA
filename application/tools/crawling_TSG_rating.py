import os
import pandas as pd
from tqdm import tqdm

from urllib.request import urlopen
from bs4 import BeautifulSoup as bs

# URL 변수
REPORTURL = "https://portal.kleague.com/common/result/resultdataPopup0057.do"
INPUT_SEQ = "meetSeq"          # 리그번호(1:K1, 2:K2)
INPUT_YEAR = "year"     # 년도(2010~)
INPUT_ROUND = "round"          # 경기번호(K1기준 1~228)

# 기타 변수 - K1, K2 경기 수 정보는 매년 변경 시 수정 필요
total_games_by_league = {"K1":228, "K2":182}

CONSOL_LEGUIDE = "Input league number(K1, K2):  "
CONSOL_YEAR = "Input year(2010~2024):  "

DATA_FRAME = ["game_number", "competition_name", "season_name", "team_name_ko", "home_team", "player_name_ko", "jersey_number", "position", "tsg_rating"]
FILENAME = "MatchRating"

def crawling_rating(league, year):
    game_numbers = total_games_by_league[league]

    for game_number in tqdm(range(1, game_numbers+1)): 
        league_query = f'{INPUT_SEQ}={league[1]}'
        year_query = f'{INPUT_YEAR}={year}'
        round_query = f'{INPUT_ROUND}={game_number}'

        url = f'{REPORTURL}?{league_query}&{year_query}&{round_query}'
        report_html = urlopen(url).read()  #
 
        report = bs(report_html, 'lxml').body   # beautifulsoup 라이브러리를 통해 html을 전부 읽어오는 작업 수행
        
        title = report.find_all('td', class_='panel-bgColor panel-th')
        #year = title[0].find_next_sibling('td').text.strip()
        competition = title[1].find_next_sibling('td').text.strip()
        #game_number = title[2].find_next_sibling('td').text.strip()

        teams = report.find_all('td', class_='bar_bottm_right_01', colspan="4") # 홈 팀과 원정 팀 정보를 추출

        rating = []
        for team in teams:                               # [home, away]
            team_name = team.text.split('(')[0].strip()  # 팀 이름 추출
            home_team = '홈' in team.text                # 홈 팀 여부 확인

            header_row = team.find_next('tr').find_all('td')          # team's header : 팀명, 홈/원정
            headers = [header.text.strip() for header in header_row]  # player's header : 등번호, 포지션, 선수명, 평점

            # 선수 데이터
            player_rows = team.find_next('tbody').find_all('tr')

            for player in player_rows:
                player_data = player.find_all('td')
                player_dict = {headers[i]: player_data[i].text.strip() for i in range(len(headers))}
                
                player_dict['game_number'] = game_number
                player_dict['competition_name'] = competition
                player_dict['season_name'] = year
                player_dict['team_name_ko'] = team_name
                player_dict['home_team'] = home_team

                rating.append(player_dict)

        rating = pd.DataFrame(rating)
        rating = rating.rename(columns = {"배번" : "jersey_number",
                                          "포지션" : "position",
                                          "선수명" : "player_name_ko",
                                          "평점" : "tsg_rating"})

        rating[DATA_FRAME].to_csv(f'tsg_rating/{game_number:03d}.csv', index=False)

if __name__ == "__main__":
    if not os.path.exists("./tsg_rating"):
        os.makedirs("./tsg_rating")

    league = input(CONSOL_LEGUIDE)
    year = input(CONSOL_YEAR)

    crawling_rating(league, year)