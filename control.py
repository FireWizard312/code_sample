import requests
import json
import base64
import time
import board
import neopixel_spi as neopixel
#sets up neopixel
NUM_PIXELS = 11
PIXEL_ORDER = neopixel.RGB

spi = board.SPI()

pixels = neopixel.NeoPixel_SPI(
    spi, NUM_PIXELS, pixel_order=PIXEL_ORDER
)
#turns all lights off
def led_off():
    pixels.deinit()
pixels.brightness = 0.3

#gets header used to access spotify api
def get_header():
    #client username and password
    client_id = "b3186d148d7943298d295f09f6c264f8"
    client_sec = "919a4d95eada4419af540dfb5e53d82c"
    #allows api to accept id and password
    client = client_id + ":" + client_sec
    bytes_id = client.encode('ascii')
    basic_enc = base64.b64encode(bytes_id)
    basic = basic_enc.decode('ascii')
    #token needed to access
    r_token = 'AQDFyYwEATPtg6Q2XuF_Q86Tx8LYWXuj-fkTyrMeJ_nb8VP8UwDpkAxEC1cJ6Yu4xYt5HoLOVANoVgalq366PvAtXZhfxWTp3g5VsTeoZ4B4rofKg3Wo8ZbJuK1gQB5GgdI'
    t_headers = {'Authorization': 'basic ' + basic}
    #api request sent
    a_token = requests.post('https://accounts.spotify.com/api/token', headers=t_headers, data={'grant_type': 'refresh_token', 'refresh_token': r_token})
    a_token_str = json.loads(a_token.content)
    #seperates the access token from the rest
    access_token = a_token_str['access_token']
    headers = {'Accept': 'application/json', 'Content-Type':'application/json', 'Authorization': 'Bearer ' + access_token}
    return headers

headers = get_header()
#api request for current volume
def get_volume():
    info = requests.get('https://api.spotify.com/v1/me/player', headers=headers)
    info_str = json.loads(info.content)
    volume_pct = int(info_str['device']['volume_percent'])
    return volume_pct


blue = (255,0,0)
blue1 = (0,255,0)
blue2 = (0,0,255)
#light control function
def volume_light():
    #gets current volume
    volume_pct = get_volume()
    #turns on certain amount of lights in accordance to current volume, segmented into 8 levels for 8 pixels
    if volume_pct == 100:
        pixels[0] = blue2
        pixels[2] = blue
        pixels[3] = blue1
        pixels[4] = blue2
        pixels[6] = blue
        pixels[7] = blue1
        pixels[8] = blue2
        pixels[10] = blue
    if volume_pct == 88:
        led_off()
        pixels[2] = blue
        pixels[3] = blue1
        pixels[4] = blue2
        pixels[6] = blue
        pixels[7] = blue1
        pixels[8] = blue2
        pixels[10] = blue
    if volume_pct == 76:
        led_off()
        pixels[3] = blue1
        pixels[4] = blue2
        pixels[6] = blue
        pixels[7] = blue1
        pixels[8] = blue2
        pixels[10] = blue
    if volume_pct == 64:
        led_off()
        pixels[4] = blue2
        pixels[6] = blue
        pixels[7] = blue1
        pixels[8] = blue2
        pixels[10] = blue
    if volume_pct == 52:
        led_off()
        pixels[6] = blue
        pixels[7] = blue1
        pixels[8] = blue2
        pixels[10] = blue
    if volume_pct == 40:
        led_off()
        pixels[7] = blue1
        pixels[8] = blue2
        pixels[10] = blue
    if volume_pct == 28:
        led_off()
        pixels[8] = blue2
        pixels[10] = blue
    if volume_pct == 16:
        led_off()
        pixels[10] = blue
    if volume_pct == 4:
        led_off()
    print(volume_pct)

volume_light()

#raise spotify volume by 12 percent
def volume_up():
    volume_pct = get_volume()
    requests.put('https://api.spotify.com/v1/me/player/volume?volume_percent=' + str(volume_pct + 12), headers=headers)

#lower spotify volume by 12 percent
def volume_down():
    volume_pct = get_volume()
    requests.put('https://api.spotify.com/v1/me/player/volume?volume_percent=' + str(volume_pct - 12), headers=headers)

#pause spotify music and flash lights
def pause_music():
    requests.put('https://api.spotify.com/v1/me/player/pause', headers=headers)
    pixels.deinit()
    time.sleep(0.1)
    volume_light()

#play spotify music and flash lights
def play_music():
    requests.put('https://api.spotify.com/v1/me/player/play', headers=headers)
    pixels.deinit()
    time.sleep(0.1)
    volume_light()

#go to previous spotify song and flash lights twice
def previous_song():
    requests.post('https://api.spotify.com/v1/me/player/previous', headers=headers)
    for i in range(2):
        pixels.deinit()
        time.sleep(0.1)
        volume_light()

#go to next spotify song and flash lights twice
def next_song():
    requests.post('https://api.spotify.com/v1/me/player/next', headers=headers)
    for i in range(2):
        pixels.deinit()
        time.sleep(0.1)
        volume_light()