from googleapiclient.discovery import build
import pandas as pd

api_key = "AIzaSyC3jmMSOraZpLw8FCR81G8EVztOgfoxTYM"


youtube = build("youtube", "v3", developerKey=api_key)

videoId="YapFhna9yWs"

def get_thumbnail(video_id):
    video = youtube.videos().list(
        part="snippet,statistics",
        id=video_id
    ).execute()["items"][0]

    thumbnail = video["snippet"]["thumbnails"]["medium"]["url"]
    return thumbnail

def get_video_infos(video_id):

    video_infos=[]

    video = youtube.videos().list(
        part="snippet,statistics",
        id=video_id
    ).execute()["items"][0]

    channel = youtube.channels().list(
        part="snippet,statistics",
        id=video["snippet"]["channelId"]
    ).execute()["items"][0]

    video_title = video["snippet"]["title"]
    channel_title = video["snippet"]["channelTitle"]
    like_count = video["statistics"]["likeCount"]
    view_count = video["statistics"]["viewCount"]
    published_date = video["snippet"]["publishedAt"]
    subscriber_count = channel["statistics"]["subscriberCount"]

    video_infos.append(
        {
            "Video Title": video_title,
            "Channel Name": channel_title,
            "Like Count": like_count,
            "Views Count": view_count,
            "Published Date": published_date,
            "Subscribers Count": subscriber_count,
        }
    )
    save_as_csv(video_infos, "documents/video_info.csv")


def get_comments(video_id):
    comments = []
    next_page_token = None

    while True:
        response = youtube.commentThreads().list(
            part="snippet,replies",
            videoId=video_id,
            maxResults=100,
            pageToken=next_page_token,
            textFormat="plainText"
        ).execute()

        for item in response["items"]:
            top = item["snippet"]["topLevelComment"]["snippet"]
            text = top["textDisplay"]
            text = text.replace("\n", " ").replace("\r", " ").strip()
            author = top["authorDisplayName"]
            author = author.lstrip("@")
            comments.append({
                "Author": author,
                "Comment Text": text,
                "Published At": top["publishedAt"],
                "Like Count": top["likeCount"],
            })
        next_page_token = response.get("nextPageToken")
        if not next_page_token:
            break

    save_as_csv(comments, "documents/comments.csv")
    save_as_excel(comments, "documents/comments.xlsx")



def save_as_csv(data, filename):
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False, encoding="utf-8")

def save_as_excel(data, filename):
    df = pd.DataFrame(data)
    df.to_excel(filename, index=False)






