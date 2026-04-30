import base64
import board
from dotenv import load_dotenv
import json
import neopixel_spi as neopixel
import os
import requests
import time

#Setting up constants and variables for LED and Spotify API
num_pixels = 8
pixel_ord = neopixel.RGB
api_request = 'https://api.spotify.com/v1/me/player'
flash_time = 0.1
spi = board.SPI()

pixels = neopixel.NeoPixel_SPI(
    spi, num_pixels, pixel_order = pixel_ord
)

pixels.brightness = 0.3

def led_off() -> None:
    #Input: Nothing
    #Output: Nothing
    #Description: Turns off all the lights on the LED strip

    pixels.deinit()

def led_on(num: int, color: tuple) -> None:
    #Input: num: int, number of lights to turn on, color: tuple, color of the light in RGB format
    #Output: Nothing
    #Description: Turns on the specified number of lights on the LED strip

    for i in range(num):
        pixels[i] = color


def get_header() -> dict:
    #Input: Nothing
    #Output: headers: dict, the authorization header for Spotify API requests
    #Description: Takes in the stored client id, secret, and refresh token to generate the access token for Spotify API requests, formatting as necessary for both the post request and the subsequent header return

    #client username and password
    load_dotenv()
    client_id = os.getenv("SPOTIFY_CLIENT_ID")
    client_sec = os.getenv("SPOTIFY_CLIENT_SECRET")

    #allows api to accept id and password
    client = client_id + ":" + client_sec
    bytes_id = client.encode('ascii')
    basic_enc = base64.b64encode(bytes_id)
    basic = basic_enc.decode('ascii')

    #token needed to access spotify api
    r_token = os.getenv("REFRESH_TOKEN")
    t_headers = {'Authorization': 'basic ' + basic}

    #api request sent
    a_token = requests.post('https://accounts.spotify.com/api/token', headers=t_headers, data={'grant_type': 'refresh_token', 'refresh_token': r_token})
    a_token_str = json.loads(a_token.content)

    #seperates the access token from the rest
    access_token = a_token_str['access_token']
    headers = {'Accept': 'application/json', 'Content-Type':'application/json', 'Authorization': 'Bearer ' + access_token}

    return headers

def get_volume(headers: dict) -> int:
    #Input: headers: dict, the authorization header for Spotify API requests
    #Output: volume_pct: int, current volume percentage of Spotify
    #Description: Sends a get request to the API to retrieve current Spotify information, then parses for volume percent and returns it

    info = requests.get(api_request, headers=headers)
    info_str = json.loads(info.content)
    volume_pct = int(info_str['device']['volume_percent'])
    return volume_pct


def volume_light():
    #Input: Nothing
    #Output: Nothing
    #Description: Checks current Spotify volume and turns on corresponding number of lights to blue on the LED strip, out of 8 total lights and 8 levels of volume

    #gets current volume
    volume_pct = get_volume()
    blue = (0, 0, 255)

    #turns on certain amount of lights in accordance to current volume, segmented into 8 levels for 8 pixels
    #led_off is called before every led_on to turn off previous light volume level
    match volume_pct:
        case 100:
            led_on(8, blue)
        case 88:
            led_off()
            led_on(7, blue)
        case 76:
            led_off()
            led_on(6, blue)
        case 64:
            led_off()
            led_on(5, blue)
        case 52:
            led_off()
            led_on(4, blue)
        case 40:
            led_off()
            led_on(3, blue)
        case 28:
            led_off()
            led_on(2, blue)
        case 16:
            led_off()
            led_on(1, blue)
        case 4:
            led_off()
    

def volume_up(headers) -> None:
    #Input: headers: dict, the authorization header for Spotify API requests
    #Output: Nothing
    #Description: Checks the current volume and sends a put request to increase the volume by 12 percent, in accordance to the 8 levels of volume

    volume_pct = get_volume(headers)
    requests.put(api_request + '/volume?volume_percent=' + str(volume_pct + 12), headers=headers)

def volume_down(headers) -> None:
    #Input: headers: dict, the authorization header for Spotify API requests
    #Output: Nothing
    #Description: Checks the current volume and sends a put request to decrease the volume by 12 percent, in accordance to the 8 levels of volume

    volume_pct = get_volume(headers)
    requests.put(api_request + '/volume?volume_percent=' + str(volume_pct - 12), headers=headers)

def pause_music(headers):
    #Input: headers: dict, the authorization header for Spotify API requests
    #Output: Nothing
    #Description: Sends a put request to pause the current music, then flashes the lights once to signify this

    requests.put(api_request + '/pause', headers=headers)
    led_off()
    time.sleep(flash_time)
    volume_light()

def play_music(headers):
    #Input: headers: dict, the authorization header for Spotify API requests
    #Output: Nothing
    #Description: Sends a put request to play the current music, then flashes the lights once to signify this

    requests.put(api_request + '/play', headers=headers)
    led_off()
    time.sleep(flash_time)
    volume_light()

def previous_song(headers):
    #Input: headers: dict, the authorization header for Spotify API requests
    #Output: Nothing
    #Description: Sends a put request to go to the previous song or return to the start of the current song, then flashes the lights twice to signify this

    requests.post(api_request + '/previous', headers=headers)
    for i in range(2):  
        led_off()
        time.sleep(flash_time)
        volume_light()

def next_song(headers):
    #Input: headers: dict, the authorization header for Spotify API requests
    #Output: Nothing
    #Description: Sends a put request to go to the next song, then flashes the lights twice to signify this

    requests.post(api_request + '/next', headers=headers)
    for i in range(2):
        led_off()
        time.sleep(flash_time)
        volume_light()