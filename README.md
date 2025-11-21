This program processes SMS messages to extract features that can be used for spam detection. It reads a dataset from a text file (english_big.txt), extracts various features of the messages, and saves the processed data in the ARFF (Attribute-Relation File Format) suitable for analysis using WEKA.

Requirements:
Python 3.x
Pandas library
Regular expressions (re)

File Structure:
english_big.txt: Input file containing SMS messages and their labels (ham or spam).
spam.arff: Output file where the processed feature set will be saved.

ARFF file Format:
Header Section:
	@RELATION: Defines the name of the dataset.
	@ATTRIBUTE: Specifies the attributes (features) of the dataset, including their names and data types.
	@DATA: Indicates the beginning of the data section.
Data Section:
	Contains the actual data, formatted as rows of comma-separated values that match the attributes specified in the header.
