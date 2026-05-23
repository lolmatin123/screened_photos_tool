.PHONY: build clean

build:
	swiftc screen_good_faces.swift -O -o screen_good_faces

clean:
	rm -f screen_good_faces
