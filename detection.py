import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from skimage import io
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib import animation
import matplotlib.image as mpimg
import matplotlib.animation as animation

pd.set_option('display.max_columns', None)


data_csv = pd.read_csv('/Users/alejandroalfaro/Downloads/state-farm-distracted-driver-detection/driver_imgs_list.csv');

data_csv.columns = [x.strip() for x in data_csv.columns]

# image_row = data_csv.loc[(data_csv['classname'] == 'c1') & (data_csv['img'] == 'img_6.jpg')]
# image_row = data_csv.query("classname == 'c1' and img == 'img_6.jpg'")


# print(image_row)

def show_image(classname, img):
    img = io.imread(f'/Users/alejandroalfaro/Downloads/state-farm-distracted-driver-detection/imgs/train/{classname}/{img}')
    fig = px.imshow(img)
    fig.show()
#
# show_image(data_csv.iloc[51].classname, data_csv.iloc[51].img)

def animate_subject(snapshots, fps=30, nSeconds=15, anim_title="new_animation"):

    # First set up the figure, the axis, and the plot element we want to animate
    fig = plt.figure( figsize=(8,8) )

    a = snapshots[0]
    im = plt.imshow(a, interpolation='none', aspect='auto', vmin=0, vmax=1)

    def animate_func(i):
        if i % fps == 0:
            print( '.', end ='' )

        im.set_array(snapshots[i])
        return [im]

    anim = animation.FuncAnimation(
                                fig, 
                                animate_func, 
                                frames = nSeconds * fps,
                                interval = 1000/fps, # in ms
                                )

    anim.save(f'{anim_title}.mp4', fps=fps)
    plt.clf()

    from IPython.display import Video

    return Video(f"{anim_title}.mp4", embed=True)


df = data_csv[data_csv.subject == 'p081']
snapshots = [ mpimg.imread(f'/Users/alejandroalfaro/Downloads/state-farm-distracted-driver-detection/imgs/train/{df.iloc[x].classname}/{df.iloc[x].img}') for x in range(len(df))]
animate_subject(snapshots)