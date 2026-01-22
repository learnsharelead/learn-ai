import unittest
from unittest.mock import patch, Mock
from utils.news_fetcher import fetch_ai_news

class TestNewsFetcher(unittest.TestCase):
    @patch('utils.news_fetcher.requests.get')
    def test_fetch_ai_news_success(self, mock_get):
        # Create a mock response object
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = b'''
        <rss version="2.0">
            <channel>
                <item>
                    <title>Test News 1</title>
                    <link>http://test.com/1</link>
                    <pubDate>Mon, 01 Jan 2024 12:00:00 GMT</pubDate>
                    <source>Test Source 1</source>
                </item>
                <item>
                    <title>Test News 2</title>
                    <link>http://test.com/2</link>
                    <pubDate>Mon, 01 Jan 2024 13:00:00 GMT</pubDate>
                    <source>Test Source 2</source>
                </item>
            </channel>
        </rss>
        '''
        mock_get.return_value = mock_response

        # Call the function
        news_items = fetch_ai_news(limit=2)

        # Assert the results
        self.assertEqual(len(news_items), 2)
        self.assertEqual(news_items[0]['title'], 'Test News 1')
        self.assertEqual(news_items[1]['title'], 'Test News 2')

    @patch('utils.news_fetcher.requests.get')
    def test_fetch_ai_news_failure(self, mock_get):
        # Configure the mock to raise an exception
        mock_get.side_effect = Exception("Failed to fetch")

        # Call the function
        news_items = fetch_ai_news()

        # Assert the fallback response
        self.assertEqual(len(news_items), 1)
        self.assertEqual(news_items[0]['title'], "Unable to fetch live news at the moment.")

if __name__ == '__main__':
    unittest.main()
