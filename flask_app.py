from flask import Flask, render_template, request
import pandas as pd
import re

from train_and_compare_models import predict_model
import youtube_data as yd


app = Flask(__name__)


def get_video_id(url):

    match = re.search(r"youtu\.be/([a-zA-Z0-9_-]+)", url)
    if match:
        return match.group(1)

    return None


@app.route("/", methods=["GET", "POST"])
def home():
    search_query = ""
    image_url = None
    data_loaded = False
    info = []
    comments = []

    if request.method == "POST":
        search_query = request.form.get("search")
        video_id = get_video_id(search_query)

        if video_id:
            image_url = yd.get_thumbnail(video_id)

            yd.get_video_infos(video_id)
            yd.get_comments(video_id)

            predict_model()

            info = pd.read_csv("documents/video_info.csv", encoding="utf-8").to_dict(orient="records")
            comments = pd.read_csv("documents/comments_with_sentiment.csv", encoding="utf-8").to_dict(orient="records")


            data_loaded = True

    return render_template(
        "index.html",
        search_query=search_query,
        image_url=image_url,

        video_info_table=info,
        video_info_columns=info[0].keys() if info else [],

        comment_table=comments,
        comment_columns=comments[0].keys() if comments else [],

        data_loaded=data_loaded
    )


if __name__ == "__main__":
    app.run(debug=True)
