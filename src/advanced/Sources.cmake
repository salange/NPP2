include_directories(${NPP2_SOURCE_DIR}/advanced)
LIST(APPEND advanced_srcs 
	${NPP2_SOURCE_DIR}/advanced/AdvancedLayerTypes.cpp
	${NPP2_SOURCE_DIR}/advanced/ChannelConvolutionLayer.cpp
) 

LIST(APPEND advanced_headers
	${NPP2_SOURCE_DIR}/advanced/AdvancedLayerTypes.h
	${NPP2_SOURCE_DIR}/advanced/ChannelConvolutionLayer.h
)