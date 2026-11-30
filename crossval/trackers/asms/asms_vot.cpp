// asms_vot.cpp
#define VOT_RECTANGLE
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>

#include "src/colotracker.h"
#include "src/region.h"
#include "vot.h"

int main(int argc, char* argv[]) {
    srand(time(NULL));

    try {
        // Initialize VOT communication
        VOT vot;

        VOTRegion region = vot.region();
        std::string imagePath = vot.frame();

        cv::Mat image = cv::imread(imagePath);
        if (image.empty()) {
            std::cerr << "Failed to load initial image: " << imagePath
                      << std::endl;
            return -1;
        }

        // Convert VOT region to cv::Rect (int, not float!)
        cv::Rect initRect;
        region >> initRect;

        ColorTracker* tracker;
        tracker = new ColorTracker();

        // Initialize ASMS tracker
        std::cout << "Initializing ASMS tracker\n";
        tracker->init(image, initRect.x, initRect.y, 
                    initRect.x + initRect.width, initRect.y + initRect.height);

        while (true) {
            imagePath = vot.frame();
            if (imagePath.empty()) {
                std::cout << "Frame path is empty, ending loop\n";
                break;
            }

            std::cout << "Processing frame: " << imagePath << std::endl;
            image = cv::imread(imagePath);
            if (image.empty()) {
                std::cout << "Image is empty, ending loop\n";
                break;
            }

            std::cout << "Updating ASMS tracker\n";
            BBox* bbox = tracker->track(image);

            if (bbox != NULL) {
                cv::Rect result(bbox->x, bbox->y, bbox->width, bbox->height);
                VOTRegion votResult;
                votResult << result;

                float confidence = 1.0f;
                vot.report(votResult, confidence);
                
                delete bbox;
            } else {
                std::cout << "Tracking failed, reporting empty region\n";
                // Report failure 
                VOTRegion votResult;
                vot.report(votResult, 0.0f);
            }
        }

        // Clean up
        delete tracker;
        std::cout << "ASMS tracker finished successfully\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}

