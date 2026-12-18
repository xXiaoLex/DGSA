import argparse
from utils import *
from Graph_generate.lastfm_data_process import LastFmDataset
from Graph_generate.lastfm_star_data_process import LastFmStarDataset
from Graph_generate.lastfm_graph import LastFmGraph
from Graph_generate.yelp_data_process import YelpDataset
from Graph_generate.yelp_graph import YelpGraph
from Graph_generate.book_data_process import BookDataset
from Graph_generate.book_graph import BookGraph
from Graph_generate.movie_graph import MovieGraph
from Graph_generate.movie_data_process import MovieDataset
DatasetDict = {
    LAST_FM_STAR: LastFmStarDataset,
    YELP_STAR: YelpDataset,
    BOOK: BookDataset,
    MOVIE:MovieDataset
}
GraphDict = {
    LAST_FM_STAR: LastFmGraph,
    YELP_STAR: YelpGraph,
    BOOK: BookGraph,
    MOVIE:MovieGraph
}

def print_movie_kg_info(kg):

    G = kg.G
    users = G.get('user', {})
    items = G.get('item', {})
    features = G.get('feature', {})

    print('Loaded interactions from UI_Interaction_data/review_dict_train.json')

    interact_count = sum(len(users[u]['interact']) for u in users)
    friends_count = sum(len(users[u]['friends']) for u in users)
    like_count = sum(len(users[u]['like']) for u in users)
    print('Load interact of size', interact_count)
    print('Load friends of size', friends_count)
    print('Load like of size', like_count)

    belong_to_count = sum(len(items[i]['belong_to']) for i in items)
    belong_to_large_count = sum(len(items[i]['belong_to_large']) for i in items)
    item_interact_count = sum(len(items[i]['interact']) for i in items)
    print('Load belong_to of size', belong_to_count)
    print('Load belong_to_large of size', belong_to_large_count)
    print('Load item-interact of size', item_interact_count)

    link_to_feature_count = sum(len(features[f]['link_to_feature']) for f in features)
    feature_belong_to_count = sum(len(features[f]['belong_to']) for f in features)
    print('Load link_to_feature of size', link_to_feature_count)
    print('Load feature->belong_to of size', feature_belong_to_count)

    print('===============END==============')
    print('Load knowledge interact...')
    print('Total {} interact edges.'.format(interact_count * 2))
    print('Load knowledge friends...')
    print('Total {} friends edges.'.format(friends_count * 2))
    print('Load knowledge like...')
    print('Total {} like edges.'.format(like_count * 2))
    print('Load knowledge belong_to...')
    print('Total {} belong_to edges.'.format(belong_to_count * 2))
    print('Load knowledge belong_to_large...')
    print('Total {} belong_to_large edges.'.format(belong_to_large_count * 2))
    print('Load knowledge link_to_feature...')
    print('Total {} link_to_feature edges.'.format(link_to_feature_count * 2))
    print('===============END==============')

    print('Load user of size', len(users))
    print('user of max id is', max(users) if users else -1)
    print('Load item of size', len(items))
    print('item of max id is', max(items) if items else -1)
    print('Load feature of size', len(features))
    print('feature of max id is', max(features) if features else -1)

def print_movie_dataset_info(dataset):

    print('Load user of size', len(dataset.user.id))
    print('user of max id is', max(dataset.user.id) if dataset.user.id else -1)
    print('Load item of size', len(dataset.item.id))
    print('item of max id is', max(dataset.item.id) if dataset.item.id else -1)
    print('Load feature of size', len(dataset.feature.id))
    print('feature of max id is', max(dataset.feature.id) if dataset.feature.id else -1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_name', type=str, default=BOOK,
                        choices=[LAST_FM_STAR, YELP_STAR, BOOK, MOVIE],
                        help='One of {LAST_FM_STAR, YELP_STAR, BOOK, MOVIE}.')
    args = parser.parse_args()
    os.makedirs(TMP_DIR[args.data_name], exist_ok=True)
    print('Load', args.data_name, 'from file...')

    if args.data_name == YELP_STAR:
        dataset = DatasetDict[args.data_name](DATA_DIR[args.data_name])
        kg = GraphDict[args.data_name](dataset)
        save_kg(args.data_name, kg)
    else:
        kg = GraphDict[args.data_name]()
        if args.data_name == MOVIE:
            print_movie_kg_info(kg)
        save_kg(args.data_name, kg)
        dataset = DatasetDict[args.data_name]()
        if args.data_name == MOVIE:
            print_movie_dataset_info(dataset)

    save_dataset(args.data_name, dataset)
    print('Save', args.data_name, 'graph and dataset successfully!')


def construct(kg):
    users = kg.G['user'].keys()
    items = kg.G['item'].keys()
    features = kg.G['feature'].keys()
    num_node = len(users) + len(items) + len(features)
    graph = np.zeros((num_node, num_node))
    for i in range(num_node):
        for j in range(num_node):
            if i < len(users) and j < len(users)+len(items):
                graph[i][j] = 1
                graph[j][i] = 1
            elif i >= len(users) and i < len(users)+len(items):
                if j-len(users)-len(items) in kg.G['item'][i-len(users)]['belong_to']:
                    graph[i][j] = 1
                    graph[j][i] = 1
            else:
                pass
    print(graph)
    return graph


if __name__ == '__main__':
    main()
