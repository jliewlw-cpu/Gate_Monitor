

this is original using virtualenv myproject

# Getting started

## install python 3.13
pyenv install 3.13

## create virtualenv named gatemonproj
pyenv virtualenv 3.13 gatemonproj

## activate/and make it auto activate
pyenv local gatemonproj

## install requirements
pip install -r requirements-260129.txt

## run the script
python rtsp_object_2.py

