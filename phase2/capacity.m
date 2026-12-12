#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
int main(void) { @autoreleasepool {
 int i=0;
 for (id<MTLDevice> gpu in MTLCopyAllDevices()) {
   printf("%d %s maxBuffer %llu recommendedWorkingSet %llu\n",i++,gpu.name.UTF8String,(unsigned long long)gpu.maxBufferLength,(unsigned long long)gpu.recommendedMaxWorkingSetSize);
 }
} return 0; }
